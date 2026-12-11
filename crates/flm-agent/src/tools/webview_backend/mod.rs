#![forbid(unsafe_code)]
//! Unified Cross-Platform Web Sandbox (`WebSandboxBackend`), Ephemeral Workspace Web Server
//! (`LocalWorkspaceWebServer`), and Playwright/Headless/CDP Browser Driver (`Track L124` & `Track L138.D.1`).
//!
//! Normative Reference: `docs/design/web_sandbox_and_browser.md` §1–§5 & `docs/design/personal_assistant_and_channels.md` §5.1–§5.2.

use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::tools::{
    webview::{DomSnapshot, WebViewSession, WebViewTabState},
    webview_runtime::{
        evaluate_script_on_session, parse_simulated_dom, trigger_click_on_session,
        trigger_input_on_session,
    },
};
pub use crate::tools::{
    webview_js_hooks::{
        PlatformBridgeSandboxBackend, WebSandboxBackendPreference, WebSandboxBackendRegistry,
        WebSandboxConfig, WebSandboxHostApiHandler, WebSandboxJsHookRegistry, WebSandboxJsHookSpec,
    },
    webview_server::{
        DynamicHttpHandler, DynamicHttpOutcome, DynamicHttpRequest, DynamicHttpResponse,
        LocalWorkspaceWebServer, compile_scss_file_sandboxed, compile_scss_source,
        handle_workspace_http_connection, handle_workspace_http_connection_with_handler,
        resolve_and_load_workspace_script, transpile_inline_ts_and_scss_in_html,
        transpile_typescript_source,
    },
};

/// Environment variable name for the system executable search path.
pub(crate) const ENV_VAR_PATH: &str = "PATH";

/// JavaScript telemetry, DOM inspection, deterministic `[e1]`..`[eN]` accessibility ref stamper,
/// and custom host RPC shim injected into every sandboxed HTML document (`Track L138.D.1`).
pub const OBSERVER_SHIM_JS: &str = r#"(function() {
  if (window.__flm_observer) return;
  var MAX_TELEMETRY = 64;
  var events = [], consoleErrors = [], networkErrors = [], rpcCounter = 0, pendingRpcs = {}, customHooks = {};
  function fmtArg(v) {
    if (v === null) return 'null';
    if (v === undefined) return 'undefined';
    if (typeof v === 'string') return v;
    if (v instanceof Error) return v.message || String(v);
    if (typeof v === 'object') { try { return JSON.stringify(v); } catch (_) { return String(v); } }
    return String(v);
  }
  function pushBounded(arr, item) {
    if (arr.length < MAX_TELEMETRY) arr.push(item);
  }
  function postTelemetry(eventType, payload) {
    var ev = Object.assign({ event_type: eventType, timestamp_ms: Date.now() }, payload);
    pushBounded(events, ev);
    try {
      if (window.flmObserverChannel && typeof window.flmObserverChannel.postMessage === 'function') {
        window.flmObserverChannel.postMessage(JSON.stringify(ev));
      } else if (window.parent && window.parent !== window) {
        window.parent.postMessage({ flm_event: ev }, '*');
      }
    } catch (_) {}
  }
  function recordConsoleError(msg) {
    var clean = String(msg || '').substring(0, 500);
    if (!clean) return;
    pushBounded(consoleErrors, clean);
  }
  function recordNetworkError(url, method, status, errMsg) {
    var entry = { url: String(url || ''), method: String(method || 'GET').toUpperCase(), status: Number(status || 0) };
    if (errMsg) entry.error = String(errMsg).substring(0, 300);
    pushBounded(networkErrors, entry);
    postTelemetry('network_error', entry);
  }
  if (typeof console !== 'undefined' && console && typeof console.error === 'function') {
    var origConsoleError = console.error;
    console.error = function() {
      var parts = [];
      for (var i = 0; i < arguments.length; i++) parts.push(fmtArg(arguments[i]));
      var msg = parts.join(' ');
      recordConsoleError(msg);
      postTelemetry('console_log', { level: 'error', message: msg });
      return origConsoleError.apply(console, arguments);
    };
  }
  window.addEventListener('error', function(ev) {
    var msg = (ev && ev.message) ? String(ev.message) : ((ev && ev.error) ? fmtArg(ev.error) : 'Unhandled error');
    var stack = (ev && ev.error && ev.error.stack) ? String(ev.error.stack) : '';
    recordConsoleError(msg);
    postTelemetry('runtime_error', {
      message: msg,
      source_line: (ev && ev.lineno) ? Number(ev.lineno) : 0,
      source_column: (ev && ev.colno) ? Number(ev.colno) : 0,
      source_url: (ev && ev.filename) ? String(ev.filename) : '',
      stack_trace: stack
    });
  });
  window.addEventListener('unhandledrejection', function(ev) {
    var reason = ev ? ev.reason : undefined;
    var msg = fmtArg(reason || 'Unhandled promise rejection');
    var stack = (reason && reason.stack) ? String(reason.stack) : '';
    recordConsoleError('UnhandledRejection: ' + msg);
    postTelemetry('unhandled_rejection', { message: msg, stack_trace: stack });
  });
  if (typeof window.fetch === 'function') {
    var origFetch = window.fetch;
    window.fetch = function(input, init) {
      var reqUrl = (typeof input === 'string') ? input : ((input && typeof input.url === 'string') ? input.url : String(input || ''));
      var reqMethod = (init && init.method) ? String(init.method) : ((input && input.method) ? String(input.method) : 'GET');
      var p;
      try {
        p = origFetch.apply(this, arguments);
      } catch (syncErr) {
        recordNetworkError(reqUrl, reqMethod, 0, fmtArg(syncErr));
        throw syncErr;
      }
      if (!p || typeof p.then !== 'function') return p;
      return p.then(function(resp) {
        if (resp && resp.ok === false) {
          recordNetworkError(reqUrl, reqMethod, resp.status || 0, null);
        }
        return resp;
      }, function(err) {
        recordNetworkError(reqUrl, reqMethod, 0, fmtArg(err));
        throw err;
      });
    };
  }
  window.__flm_observer = {
    getEvents: function() { return events; },
    getConsoleErrors: function() { return consoleErrors.slice(); },
    getNetworkErrors: function() { return networkErrors.slice(); },
    _resolveRpc: function(rpcId, ok, payload) {
      var entry = pendingRpcs[rpcId];
      if (!entry) return;
      delete pendingRpcs[rpcId];
      window.flmHost.lastResult = payload;
      if (ok) entry.resolve(payload);
      else entry.reject(new Error(typeof payload === 'string' ? payload : JSON.stringify(payload)));
    },
    inspectDom: function() {
      var elems = [], ariaLines = [], refCounter = 0;
      var nodes = document.querySelectorAll('a, button, input, select, textarea, [role="button"], [role="link"], [role="tab"], [contenteditable], [onclick]');
      for (var i = 0; i < nodes.length && i < 100; i++) {
        var el = nodes[i], rect = el.getBoundingClientRect(), visible = rect.width > 0 && rect.height > 0;
        var refId = el.getAttribute('data-flm-ref') || ('e' + (++refCounter));
        el.setAttribute('data-flm-ref', refId);
        var tag = el.tagName.toLowerCase();
        var txt = (el.innerText || el.value || el.getAttribute('placeholder') || '').substring(0, 80).trim();
        elems.push({
          ref_id: refId, tag: tag, id: el.id || null,
          classes: el.className ? String(el.className).trim().split(/\s+/) : [],
          selector: el.id ? ('#' + el.id) : tag, text: txt,
          bounding_box: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
          is_interactive: true, is_visible: visible
        });
        if (visible) ariaLines.push('[' + refId + '] ' + tag + ' "' + txt + '" (x=' + Math.round(rect.x) + ',y=' + Math.round(rect.y) + ')');
      }
      var snap = {
        title: document.title || '',
        visible_text_summary: (document.body ? document.body.innerText : '').substring(0, 1000).trim(),
        computed_viewport: { width: window.innerWidth || 390, height: window.innerHeight || 844 },
        overflow_detected: false, interactive_elements: elems, aria_ref_summary: ariaLines, timestamp_ms: Date.now()
      };
      if (consoleErrors.length > 0) snap.console_errors = consoleErrors.slice();
      if (networkErrors.length > 0) snap.network_errors = networkErrors.slice();
      return snap;
    }
  };
  window.addEventListener('message', function(ev) {
    var data = ev && ev.data;
    if (data && typeof data === 'object' && data.flm_host_rpc_result) {
      var res = data.flm_host_rpc_result;
      window.__flm_observer._resolveRpc(res.rpc_id, res.ok !== false, res.result !== undefined ? res.result : res.error);
    }
  });
  window.flmHost = {
    lastResult: null,
    registerHook: function(hookName, fn) { customHooks[hookName] = fn; },
    invoke: function(apiName, args) {
      var normalizedArgs = (args === undefined || args === null) ? {} : args;
      if (typeof customHooks[apiName] === 'function') {
        try { var localOut = customHooks[apiName](normalizedArgs); window.flmHost.lastResult = localOut; return Promise.resolve(localOut); }
        catch (err) { return Promise.reject(err); }
      }
      var rpcId = 'rpc_' + (++rpcCounter) + '_' + Date.now();
      if (window.flmObserverChannel && typeof window.flmObserverChannel.postMessage === 'function') {
        return new Promise(function(resolve, reject) {
          pendingRpcs[rpcId] = { resolve: resolve, reject: reject };
          window.flmObserverChannel.postMessage(JSON.stringify({ event_type: 'host_rpc_request', rpc_id: rpcId, api: String(apiName), args: normalizedArgs, timestamp_ms: Date.now() }));
        });
      }
      if (window.parent && window.parent !== window) {
        return new Promise(function(resolve, reject) {
          pendingRpcs[rpcId] = { resolve: resolve, reject: reject };
          window.parent.postMessage({ flm_host_rpc: { rpc_id: rpcId, api: String(apiName), args: normalizedArgs } }, '*');
        });
      }
      var rpcHeaders = { 'Content-Type': 'application/json' };
      if (typeof window.__FLM_RPC_CSRF_TOKEN === 'string' && window.__FLM_RPC_CSRF_TOKEN.length > 0) {
        rpcHeaders['X-Flm-Csrf-Token'] = window.__FLM_RPC_CSRF_TOKEN;
      }
      return fetch('/__flm_rpc', { method: 'POST', headers: rpcHeaders, body: JSON.stringify({ api: String(apiName), args: normalizedArgs }) }).then(function(r) { return r.json(); });
    }
  };
})();"#;

/// Canonical backend discriminator for the cross-platform Web Sandbox (`docs/design/web_sandbox_and_browser.md` §2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WebSandboxBackendKind {
    /// Headless Playwright / Chromium browser process with ephemeral loopback server (`CLI` / headless desktop).
    PlaywrightHeadless,
    /// Native OS `WebView` (`webview_flutter` `WKWebView` / `android.webkit.WebView`) bridged over FFI.
    NativePlatformWebView,
    /// Browser HTML5 `<iframe srcdoc>` bridged over `window.postMessage` (`wasm32` / Flutter Web).
    WebIframeSrcDoc,
    /// Deterministic in-process DOM/JS engine with multi-page workspace resolution.
    EmbeddedDomEngine,
}

impl WebSandboxBackendKind {
    /// Returns the canonical wire identifier for this backend kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PlaywrightHeadless => "playwright_headless",
            Self::NativePlatformWebView => "native_platform_webview",
            Self::WebIframeSrcDoc => "web_iframe_srcdoc",
            Self::EmbeddedDomEngine => "embedded_dom_engine",
        }
    }
}

/// Security and execution policy governing agent actions inside the Web Sandbox (`docs/design/web_sandbox_and_browser.md` §2.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebSandboxSecurityPolicy {
    /// Whether the agent is permitted to execute arbitrary JavaScript (`WebViewAction::Evaluate`).
    pub allow_js_eval: bool,
    /// Whether the agent is permitted to navigate to non-loopback external `http(s)://` origins.
    pub allow_external_navigation: bool,
    /// Whether local workspace files (`.html`, `.css`, `.js`, images) may be mounted and navigated.
    pub allow_local_workspace: bool,
}

impl Default for WebSandboxSecurityPolicy {
    fn default() -> Self {
        Self::recommended_balanced()
    }
}

impl WebSandboxSecurityPolicy {
    /// Strict Read-Only posture: permits DOM inspection and local workspace HTML preview,
    /// but forbids arbitrary JS evaluation (`Evaluate`) and external network navigation.
    #[must_use]
    pub const fn strict_read_only() -> Self {
        Self {
            allow_js_eval: false,
            allow_external_navigation: false,
            allow_local_workspace: true,
        }
    }

    /// Recommended Balanced posture: permits local workspace pages and JS evaluation inside the
    /// isolated sandbox, plus loopback/workspace navigation.
    #[must_use]
    pub const fn recommended_balanced() -> Self {
        Self {
            allow_js_eval: true,
            allow_external_navigation: true,
            allow_local_workspace: true,
        }
    }

    /// Autonomous Developer posture: full JS evaluation, local workspace serving, and external URLs.
    #[must_use]
    pub const fn permissive() -> Self {
        Self {
            allow_js_eval: true,
            allow_external_navigation: true,
            allow_local_workspace: true,
        }
    }
}

/// Unified trait implemented by all cross-platform Web Sandbox backends (`docs/design/web_sandbox_and_browser.md` §2.2 & `Track L138.D.1`).
pub trait WebSandboxBackend: Send + Sync + std::fmt::Debug {
    /// Returns the backend kind identifier.
    fn kind(&self) -> WebSandboxBackendKind;

    /// Mounts an HTML payload (resolving relative workspace assets when `workspace_root` is set)
    /// and returns the resulting [`DomSnapshot`].
    ///
    /// # Errors
    ///
    /// Returns an error string if mounting or parsing the HTML fails.
    fn load_html(
        &self,
        session: &mut WebViewSession,
        html: &str,
        workspace_root: Option<&Path>,
        entry_rel_path: Option<&str>,
    ) -> Result<DomSnapshot, String>;

    /// Navigates `session` to `target` (a workspace-relative path such as `"about.html"`, a loopback
    /// URL, or an external `https://` URL gated by `policy`).
    ///
    /// # Errors
    ///
    /// Returns an error string if navigation is blocked by `policy` or loading the target fails.
    fn navigate(
        &self,
        session: &mut WebViewSession,
        target: &str,
        workspace_root: Option<&Path>,
        policy: &WebSandboxSecurityPolicy,
    ) -> Result<DomSnapshot, String>;

    /// Dispatches a synthetic click on `selector` (including `"@eN"` / `"eN"` refs) or `(x, y)` coordinates.
    ///
    /// # Errors
    ///
    /// Returns an error string if dispatching the click fails.
    fn click(
        &self,
        session: &mut WebViewSession,
        selector: Option<&str>,
        x: Option<f64>,
        y: Option<f64>,
        workspace_root: Option<&Path>,
    ) -> Result<DomSnapshot, String>;

    /// Types `value` into the element matching `selector` (including `"@eN"` / `"eN"` refs) and fires `input`/`change`.
    ///
    /// # Errors
    ///
    /// Returns an error string if dispatching the text input fails.
    fn input(
        &self,
        session: &mut WebViewSession,
        selector: &str,
        value: &str,
    ) -> Result<DomSnapshot, String>;

    /// Selects an `<option>` in a `<select>` element matching `selector` by `value_or_label` (`Track L138.D.1`).
    ///
    /// # Errors
    ///
    /// Returns an error string if option selection fails.
    fn select(
        &self,
        session: &mut WebViewSession,
        selector: &str,
        value_or_label: &str,
    ) -> Result<DomSnapshot, String> {
        let _res = trigger_select_on_session(session, selector, value_or_label);
        Ok(snapshot_or_empty(session))
    }

    /// Scrolls the window or scrollable container matching `selector` by `(delta_x, delta_y)` (`Track L138.D.1`).
    ///
    /// # Errors
    ///
    /// Returns an error string if scrolling fails.
    fn scroll(
        &self,
        session: &mut WebViewSession,
        selector: Option<&str>,
        delta_x: f64,
        delta_y: f64,
    ) -> Result<DomSnapshot, String> {
        let _target = trigger_scroll_on_session(session, selector, delta_x, delta_y);
        Ok(snapshot_or_empty(session))
    }

    /// Dispatches `keydown`/`keyup` for `key` (`"Enter"`, `"Escape"`, `"Tab"`, `"ArrowDown"`, etc.) (`Track L138.D.1`).
    ///
    /// # Errors
    ///
    /// Returns an error string if key dispatch fails.
    fn press_key(
        &self,
        session: &mut WebViewSession,
        key: &str,
        selector: Option<&str>,
    ) -> Result<DomSnapshot, String> {
        let _res = trigger_press_key_on_session(session, key, selector);
        Ok(snapshot_or_empty(session))
    }

    /// Dispatches `mouseenter`/`mouseover` on `selector` (`Track L138.D.1`).
    ///
    /// # Errors
    ///
    /// Returns an error string if hover dispatch fails.
    fn hover(&self, session: &mut WebViewSession, selector: &str) -> Result<DomSnapshot, String> {
        let _res = trigger_hover_on_session(session, selector);
        Ok(snapshot_or_empty(session))
    }

    /// Lists open tabs/pages in `session` (`Track L138.D.1`).
    ///
    /// # Errors
    ///
    /// Returns an error string if tab enumeration fails.
    fn list_tabs(&self, session: &mut WebViewSession) -> Result<Vec<WebViewTabState>, String> {
        session.sync_active_tab(None);
        Ok(session.tabs.clone())
    }

    /// Switches the active tab/page in `session` to `tab_id` (`Track L138.D.1`).
    ///
    /// # Errors
    ///
    /// Returns an error string if switching tabs fails.
    fn switch_tab(
        &self,
        session: &mut WebViewSession,
        tab_id: &str,
    ) -> Result<DomSnapshot, String> {
        let _existed = session.switch_to_tab(tab_id);
        Ok(snapshot_or_empty(session))
    }

    /// Evaluates a JavaScript expression or statement block against `session`, enforcing `policy.allow_js_eval`.
    ///
    /// # Errors
    ///
    /// Returns an error string if JS evaluation is forbidden by `policy` or throws a runtime error.
    fn evaluate_js(
        &self,
        session: &mut WebViewSession,
        script: &str,
        policy: &WebSandboxSecurityPolicy,
    ) -> Result<String, String>;

    /// Captures a visual viewport screenshot (`data:image/...`) and stores it on `session`.
    ///
    /// # Errors
    ///
    /// Returns an error string if screenshot capture fails.
    fn capture_screenshot(&self, session: &mut WebViewSession) -> Result<String, String>;
}

/// Normalizes a relative path and ensures it does not escape the workspace root via `..`.
///
/// # Errors
///
/// Returns an error string if `href` is empty, absolute, or escapes `workspace_root`.
pub fn resolve_contained_workspace_path(
    workspace_root: &Path,
    base_rel_path: &str,
    href: &str,
) -> Result<PathBuf, String> {
    let clean_href = href
        .split('#')
        .next()
        .unwrap_or("")
        .split('?')
        .next()
        .unwrap_or("")
        .trim();
    if clean_href.is_empty() {
        return Err("empty relative path".to_owned());
    }
    let rel_base = if clean_href.starts_with('/') {
        PathBuf::from(clean_href.trim_start_matches('/'))
    } else {
        Path::new(base_rel_path)
            .parent()
            .unwrap_or_else(|| Path::new(""))
            .join(clean_href)
    };
    let mut normalized = PathBuf::new();
    for comp in rel_base.components() {
        match comp {
            Component::Normal(seg) => normalized.push(seg),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(format!(
                        "path traversal outside workspace root rejected: {href}"
                    ));
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "absolute path rejected in workspace sandbox: {href}"
                ));
            }
        }
    }
    Ok(workspace_root.join(normalized))
}

/// `file:` URL scheme prefix (case-insensitive) a model may use for a workspace page.
const FILE_URL_SCHEME: &str = "file:";

/// Maps a page target to a workspace-relative entry path before containment checks.
///
/// Models address workspace pages as `file:` URLs with an empty or `localhost` authority, as
/// host-absolute paths under `workspace_root` (often with shell-escaped `\ ` or URL-encoded
/// `%20` spaces, e.g. iOS `Application Support`), or sandbox-absolute (`/site/index.html`, the
/// root the shell and file tools show). All name `site/index.html`;
/// [`resolve_contained_workspace_path`] still rejects traversal out of `workspace_root` afterwards.
#[must_use]
pub fn normalize_workspace_entry_target(workspace_root: &Path, target: &str) -> String {
    let mut entry = target.trim();
    if let (Some(scheme), Some(after_scheme)) = (
        entry.get(..FILE_URL_SCHEME.len()),
        entry.get(FILE_URL_SCHEME.len()..),
    ) && scheme.eq_ignore_ascii_case(FILE_URL_SCHEME)
    {
        entry = after_scheme;
        if let Some(after_authority) = entry.strip_prefix("//") {
            entry = after_authority
                .strip_prefix("localhost")
                .unwrap_or(after_authority);
        }
    }
    let unescaped = entry
        .replace(ESCAPED_SPACE_SHELL, " ")
        .replace(ESCAPED_SPACE_URL, " ");
    let relative = workspace_root
        .to_str()
        .and_then(|root| unescaped.strip_prefix(root.trim_end_matches('/')))
        .filter(|rest| rest.is_empty() || rest.starts_with('/'))
        .unwrap_or(&unescaped);
    relative.trim_start_matches('/').to_owned()
}

/// Shell-escaped space a model copies from `ls`/`pwd` output into a page path.
const ESCAPED_SPACE_SHELL: &str = "\\ ";
/// URL-encoded space in a `file:` URL.
const ESCAPED_SPACE_URL: &str = "%20";
/// Retry guidance for a missing page: models often guess `/tmp/...` or host paths.
const WORKSPACE_PAGE_PATH_HINT: &str = "Pages resolve against the agent workspace, where \
     file_write saves them: pass the same workspace-relative path file_write used (for example \
     `site/index.html`), not a /tmp or host path";

/// Reads an `.html` file from `workspace_root` after validating path containment.
///
/// # Errors
///
/// Returns an error string if path resolution fails or the file cannot be read.
pub fn read_workspace_html(workspace_root: &Path, entry_rel_path: &str) -> Result<String, String> {
    let entry = normalize_workspace_entry_target(workspace_root, entry_rel_path);
    let full_entry = resolve_contained_workspace_path(workspace_root, "", &entry)?;
    std::fs::read_to_string(&full_entry).map_err(|e| {
        format!(
            "failed to read workspace HTML {}: {e}. {WORKSPACE_PAGE_PATH_HINT}",
            full_entry.display()
        )
    })
}

/// Injects [`OBSERVER_SHIM_JS`] into `raw_html` if not already present.
#[must_use]
pub fn inject_observer_shim(raw_html: &str) -> String {
    if raw_html.contains("__flm_observer") {
        return raw_html.to_owned();
    }
    let shim_tag = format!("<script id=\"flm-observer-shim\">\n{OBSERVER_SHIM_JS}\n</script>");
    if let Some(head_idx) = raw_html.to_ascii_lowercase().find("<head>") {
        let mut out = raw_html.to_owned();
        out.insert_str(head_idx + "<head>".len(), &format!("\n{shim_tag}\n"));
        out
    } else {
        format!("{shim_tag}\n{raw_html}")
    }
}

pub(crate) fn inject_custom_js_bootstrap(
    raw_html: &str,
    bootstrap_js: &str,
    init_scripts: &[String],
) -> String {
    let mut combined = String::new();
    if !bootstrap_js.trim().is_empty() {
        combined.push_str(bootstrap_js.trim());
        combined.push('\n');
    }
    for script in init_scripts {
        let trimmed = script.trim();
        if !trimmed.is_empty() {
            combined.push_str(trimmed);
            if !trimmed.ends_with(';') {
                combined.push(';');
            }
            combined.push('\n');
        }
    }
    if combined.is_empty() || raw_html.contains("id=\"flm-custom-js-hooks\"") {
        return raw_html.to_owned();
    }
    let hook_tag = format!("<script id=\"flm-custom-js-hooks\">\n{combined}</script>");
    if let Some(head_idx) = raw_html.to_ascii_lowercase().find("<head>") {
        let mut out = raw_html.to_owned();
        out.insert_str(head_idx + "<head>".len(), &format!("\n{hook_tag}\n"));
        out
    } else {
        format!("{hook_tag}\n{raw_html}")
    }
}

/// Deterministic in-process DOM & JS sandbox backend with multi-page workspace navigation.
///
/// Supports `<a href="...">` link traversal, `<button onclick="...">` execution,
/// and direct `window.flmHost.invoke` dispatch.
#[derive(Debug, Clone)]
pub struct EmbeddedDomSandboxBackend {
    js_hooks: Option<WebSandboxJsHookRegistry>,
    custom_init_scripts: Vec<String>,
    allow_custom_host_apis: bool,
}

impl Default for EmbeddedDomSandboxBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl EmbeddedDomSandboxBackend {
    /// Creates a new `EmbeddedDomSandboxBackend`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            js_hooks: None,
            custom_init_scripts: Vec::new(),
            allow_custom_host_apis: true,
        }
    }

    /// Creates an [`EmbeddedDomSandboxBackend`] configured from [`WebSandboxConfig`].
    #[must_use]
    pub fn from_config(config: &WebSandboxConfig) -> Self {
        Self {
            js_hooks: Some(WebSandboxJsHookRegistry::shared()),
            custom_init_scripts: config.custom_init_scripts.clone(),
            allow_custom_host_apis: config.allow_custom_host_apis,
        }
    }

    /// Attaches an explicit [`WebSandboxJsHookRegistry`].
    #[must_use]
    pub fn with_js_hooks(mut self, js_hooks: WebSandboxJsHookRegistry) -> Self {
        self.js_hooks = Some(js_hooks);
        self
    }

    /// Sets whether custom host APIs (`window.flmHost.invoke`) are permitted.
    #[must_use]
    pub const fn with_allow_custom_host_apis(mut self, allow: bool) -> Self {
        self.allow_custom_host_apis = allow;
        self
    }

    /// Returns the active [`WebSandboxJsHookRegistry`].
    #[must_use]
    pub fn js_hooks(&self) -> WebSandboxJsHookRegistry {
        self.js_hooks
            .clone()
            .unwrap_or_else(WebSandboxJsHookRegistry::shared)
    }

    fn bind_session_hooks(&self, session: &mut WebViewSession) {
        if session.js_hooks.is_none() {
            session.js_hooks = Some(self.js_hooks());
        }
        session.allow_custom_host_apis = self.allow_custom_host_apis;
    }
}

impl WebSandboxBackend for EmbeddedDomSandboxBackend {
    fn kind(&self) -> WebSandboxBackendKind {
        WebSandboxBackendKind::EmbeddedDomEngine
    }

    fn load_html(
        &self,
        session: &mut WebViewSession,
        html: &str,
        workspace_root: Option<&Path>,
        entry_rel_path: Option<&str>,
    ) -> Result<DomSnapshot, String> {
        self.bind_session_hooks(session);
        let rel = entry_rel_path.unwrap_or("index.html");
        let transpiled = transpile_inline_ts_and_scss_in_html(html, workspace_root);
        let with_shim = inject_observer_shim(&transpiled);
        let with_hooks = inject_custom_js_bootstrap(
            &with_shim,
            &self.js_hooks().render_bootstrap_js(),
            &self.custom_init_scripts,
        );
        let stamped = crate::tools::webview_runtime::stamp_flm_refs_in_html(&with_hooks);
        session.network_errors.clear();
        session.html_source = Some(stamped.clone());
        let snap = parse_simulated_dom(&stamped);
        session.dom_snapshot = Some(snap);
        crate::tools::webview_dom_js::reset_dom_js_session(session);
        for init_js in &self.custom_init_scripts {
            let init_out = evaluate_script_on_session(session, init_js);
            tracing::trace!(
                output_len = init_out.len(),
                "evaluated custom init script on session"
            );
        }
        crate::tools::webview_runtime::execute_page_scripts(
            session,
            &transpiled,
            workspace_root,
            rel,
        );
        session.sync_telemetry_into_snapshot();
        session.sync_active_tab(entry_rel_path);
        Ok(snapshot_or_empty(session))
    }

    fn navigate(
        &self,
        session: &mut WebViewSession,
        target: &str,
        workspace_root: Option<&Path>,
        policy: &WebSandboxSecurityPolicy,
    ) -> Result<DomSnapshot, String> {
        self.bind_session_hooks(session);
        let trimmed = target.trim();
        let classification =
            crate::tools::webview_server_security::classify_strict_loopback_http_url(trimmed)?;
        match classification {
            crate::tools::webview_server_security::LoopbackUrlClassification::External => {
                if !policy.allow_external_navigation {
                    return Err(format!(
                        "PermissionDenied: external URL navigation to '{trimmed}' is disabled by WebSandboxSecurityPolicy"
                    ));
                }
                Ok(snapshot_or_empty(session))
            }
            crate::tools::webview_server_security::LoopbackUrlClassification::Loopback(parsed) => {
                #[cfg(target_arch = "wasm32")]
                {
                    Err(format!(
                        "PermissionDenied: loopback HTTP navigation to '{trimmed}' (host '{}', authority '{}', port {}, path '{}') is unavailable on wasm32",
                        parsed.host_header,
                        parsed.registry_authority,
                        parsed.port,
                        parsed.request_path,
                    ))
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let rel_path = parsed.request_path.trim_start_matches('/');
                    let entry_rel = if rel_path.is_empty() {
                        "index.html"
                    } else {
                        rel_path
                    };
                    let (_status, body) =
                        crate::tools::webview_server_security::fetch_active_loopback_http_text(
                            &parsed,
                            trimmed,
                            crate::tools::webview_server_security::MAX_LOOPBACK_RESPONSE_BYTES,
                        )?;
                    if body.trim().is_empty() {
                        return Err(format!(
                            "loopback workspace server '{trimmed}' returned an empty HTML body"
                        ));
                    }
                    session.sync_active_tab(Some(trimmed));
                    let snap = self.load_html(session, &body, workspace_root, Some(entry_rel))?;
                    session.sync_active_tab(Some(trimmed));
                    Ok(snap)
                }
            }
            crate::tools::webview_server_security::LoopbackUrlClassification::NotHttp => {
                if !policy.allow_local_workspace {
                    return Err(
                        "PermissionDenied: local workspace navigation is disabled by policy"
                            .to_owned(),
                    );
                }
                let Some(root) = workspace_root else {
                    return Err(format!(
                        "cannot navigate to relative path '{trimmed}' without an attached workspace_root"
                    ));
                };
                let raw_html = read_workspace_html(root, trimmed)?;
                self.load_html(session, &raw_html, Some(root), Some(trimmed))
            }
        }
    }

    fn click(
        &self,
        session: &mut WebViewSession,
        selector: Option<&str>,
        x: Option<f64>,
        y: Option<f64>,
        workspace_root: Option<&Path>,
    ) -> Result<DomSnapshot, String> {
        self.bind_session_hooks(session);
        if let (Some(sel), Some(html)) = (selector, session.html_source.clone())
            && let Some(href) = find_anchor_href_for_selector(&html, sel)
            && !href.starts_with("http://")
            && !href.starts_with("https://")
            && !href.starts_with('#')
            && let Some(root) = workspace_root
        {
            match read_workspace_html(root, &href) {
                Ok(raw_html) => return self.load_html(session, &raw_html, Some(root), Some(&href)),
                Err(err) => {
                    tracing::debug!(error = %err, href, "relative anchor click navigation failed");
                }
            }
        }
        let (ok, detail) = trigger_click_on_session(session, selector, x, y);
        tracing::trace!(ok, detail = %detail, "triggered click on session");
        Ok(snapshot_or_empty(session))
    }

    fn input(
        &self,
        session: &mut WebViewSession,
        selector: &str,
        value: &str,
    ) -> Result<DomSnapshot, String> {
        self.bind_session_hooks(session);
        let ok = trigger_input_on_session(session, selector, value);
        tracing::trace!(ok, "triggered input on session");
        Ok(snapshot_or_empty(session))
    }

    fn evaluate_js(
        &self,
        session: &mut WebViewSession,
        script: &str,
        policy: &WebSandboxSecurityPolicy,
    ) -> Result<String, String> {
        if !policy.allow_js_eval {
            return Err(
                "PermissionDenied: JavaScript evaluation (`Evaluate`) is disabled by WebSandboxSecurityPolicy (`allow_js_eval = false`)".to_owned(),
            );
        }
        self.bind_session_hooks(session);
        let result = evaluate_script_on_session(session, script);
        if let Some(err_msg) = result.strip_prefix("Error: PermissionDenied:") {
            return Err(format!("PermissionDenied:{err_msg}"));
        }
        Ok(result)
    }

    fn capture_screenshot(&self, session: &mut WebViewSession) -> Result<String, String> {
        let (svg, data_url, width, height) = render_session_screenshot_svg(session);
        tracing::trace!(
            width,
            height,
            svg_len = svg.len(),
            "captured screenshot svg"
        );
        session.last_screenshot_data_url = Some(data_url.clone());
        Ok(data_url)
    }
}

pub mod webview_cdp;
pub use self::webview_cdp::{
    CdpBrowserClient, CdpCallRecord, CdpTargetInfo, PersistentBrowserProfile,
    PlaywrightBrowserBackend,
};

pub mod webview_backend_tail;
pub(crate) use self::webview_backend_tail::{find_anchor_href_for_selector, snapshot_or_empty};
pub use self::webview_backend_tail::{
    find_tag_attr_for_selector, render_session_screenshot_svg, trigger_hover_on_session,
    trigger_press_key_on_session, trigger_scroll_on_session, trigger_select_on_session,
};
