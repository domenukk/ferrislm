#![forbid(unsafe_code)]
//! Virtual Filesystem (VFS) and app-local asset serving for `flm-sandbox://`.
//!
//! Implements milestone **L27.13** providing secure path resolution,
//! offline asset delivery for iOS `WKURLSchemeHandler` and Android `WebViewAssetLoader`,
//! volatile RAM buffer storage for Anonymous mode, and automatic injection of mobile
//! viewport meta tags, touch-action CSS, and `window.__flm_observer` telemetry shims.

use std::{
    collections::HashMap,
    fs,
    path::{Component, Path, PathBuf},
    sync::{Arc, RwLock},
};

use serde::{Deserialize, Serialize};

use crate::error::ChatError;

/// Custom URI scheme identifier for sandboxed apps.
pub const SANDBOX_URI_SCHEME: &str = "flm-sandbox";

/// Android virtual asset domain mapped to `WebViewAssetLoader`.
pub const ANDROID_SANDBOX_HOST: &str = "flm-sandbox.local";

/// Standard Content Security Policy blocking external exfiltration while enabling local execution.
pub const DEFAULT_SANDBOX_CSP: &str = "default-src 'self' flm-sandbox: blob: data: 'unsafe-inline' 'unsafe-eval'; connect-src 'self' flm-sandbox: blob: data:; img-src 'self' flm-sandbox: blob: data:; media-src 'self' flm-sandbox: blob: data:; frame-src 'self' flm-sandbox: blob: data:;";

/// Standard mobile viewport meta tag injected into HTML payloads.
pub const VIEWPORT_META_TAG: &str = r#"<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">"#;

/// Standard touch-action normalization CSS injected into HTML payloads.
pub const TOUCH_ACTION_CSS: &str = r#"<style id="flm-touch-action">html, body { touch-action: manipulation; box-sizing: border-box; margin: 0; padding: 0; }</style>"#;

/// Lightweight JS telemetry shim source code.
pub const OBSERVER_TELEMETRY_SHIM_JS: &str = r#"(function() {
  if (window.__flm_observer) return;
  var events = [];
  function postTelemetry(eventType, payload) {
    var event = Object.assign({
      event_type: eventType,
      timestamp_ms: Date.now()
    }, payload);
    events.push(event);
    try {
      if (window.flmObserverChannel && typeof window.flmObserverChannel.postMessage === 'function') {
        window.flmObserverChannel.postMessage(JSON.stringify(event));
      } else if (window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.flmObserver) {
        window.webkit.messageHandlers.flmObserver.postMessage(JSON.stringify(event));
      } else if (window.parent && window.parent !== window) {
        window.parent.postMessage({ flm_event: event }, '*');
      }
    } catch (e) {}
  }

  var origLog = console.log, origInfo = console.info, origWarn = console.warn, origError = console.error;
  console.log = function() {
    var msg = Array.prototype.slice.call(arguments).map(String).join(' ');
    postTelemetry('console_log', { level: 'log', message: msg });
    origLog.apply(console, arguments);
  };
  console.info = function() {
    var msg = Array.prototype.slice.call(arguments).map(String).join(' ');
    postTelemetry('console_log', { level: 'info', message: msg });
    origInfo.apply(console, arguments);
  };
  console.warn = function() {
    var msg = Array.prototype.slice.call(arguments).map(String).join(' ');
    postTelemetry('console_log', { level: 'warn', message: msg });
    origWarn.apply(console, arguments);
  };
  console.error = function() {
    var msg = Array.prototype.slice.call(arguments).map(String).join(' ');
    postTelemetry('console_log', { level: 'error', message: msg });
    origError.apply(console, arguments);
  };

  window.onerror = function(msg, src, lineno, colno, err) {
    postTelemetry('runtime_error', {
      message: String(msg),
      source_line: lineno || 0,
      source_column: colno || 0,
      source_url: src || '',
      stack_trace: (err && err.stack) ? String(err.stack) : ((src || '') + ':' + (lineno || 0))
    });
    return false;
  };

  window.addEventListener('unhandledrejection', function(e) {
    var reason = e.reason;
    postTelemetry('unhandled_rejection', {
      message: reason ? (reason.message || String(reason)) : 'Unhandled Promise Rejection',
      stack_trace: (reason && reason.stack) ? String(reason.stack) : String(reason)
    });
  });

  function inspectDom() {
    var doc = document.documentElement;
    var body = document.body;
    var vpWidth = window.innerWidth || (doc ? doc.clientWidth : 0);
    var vpHeight = window.innerHeight || (doc ? doc.clientHeight : 0);
    var scWidth = Math.max(doc ? doc.scrollWidth : 0, body ? body.scrollWidth : 0);
    var scHeight = Math.max(doc ? doc.scrollHeight : 0, body ? body.scrollHeight : 0);
    var overflow = scWidth > vpWidth + 2 || scHeight > vpHeight + 2;

    var elems = [];
    var nodes = document.querySelectorAll('button, a, input, select, textarea, [role="button"], [onclick]');
    for (var i = 0; i < nodes.length && i < 100; i++) {
      var el = nodes[i];
      var rect = el.getBoundingClientRect();
      elems.push({
        tag: el.tagName.toLowerCase(),
        id: el.id || null,
        text: (el.innerText || el.value || '').substring(0, 80).trim(),
        bounding_box: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
        is_interactive: true,
        is_visible: rect.width > 0 && rect.height > 0
      });
    }

    var snapshot = {
      title: document.title || '',
      visible_text_summary: (body ? body.innerText : '').substring(0, 1000).trim(),
      computed_viewport: { width: vpWidth, height: vpHeight },
      overflow_detected: overflow,
      interactive_elements: elems
    };

    if (overflow) {
      postTelemetry('layout_overflow', {
        viewport_width: vpWidth,
        scroll_width: scWidth,
        viewport_height: vpHeight,
        scroll_height: scHeight
      });
    }
    return snapshot;
  }

  window.__flm_observer = {
    getEvents: function() { return events; },
    inspectDom: function() {
      var snap = inspectDom();
      postTelemetry('dom_snapshot', snap);
      return snap;
    },
    triggerClick: function(sel) {
      var el = document.querySelector(sel);
      if (el) { el.click(); return true; }
      return false;
    },
    setInputValue: function(sel, val) {
      var el = document.querySelector(sel);
      if (el) {
        el.value = val;
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
        return true;
      }
      return false;
    }
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function() {
      setTimeout(function() { window.__flm_observer.inspectDom(); }, 50);
    });
  } else {
    setTimeout(function() { window.__flm_observer.inspectDom(); }, 50);
  }
})();"#;

/// Errors arising from VFS asset resolution and security confinement.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum VfsError {
    /// URI string is not a valid sandbox URL.
    #[error("invalid sandbox uri '{uri}': {details}")]
    InvalidUri {
        /// Malformed URI string.
        uri: String,
        /// Detail explaining parse failure.
        details: String,
    },

    /// Path contains directory traversal or escapes confinement.
    #[error("path escape detected in '{path}': {reason}")]
    PathEscape {
        /// Target path.
        path: String,
        /// Reason for rejection.
        reason: String,
    },

    /// Requested resource was not found.
    #[error("resource not found: project='{project_id}', path='{relative_path}'")]
    NotFound {
        /// Project ID.
        project_id: String,
        /// Relative asset path.
        relative_path: String,
    },

    /// Null byte in path string.
    #[error("null byte detected in path: '{0}'")]
    NullByteDetected(String),

    /// File I/O failure.
    #[error("I/O error reading asset '{path}': {details}")]
    IoError {
        /// Target path.
        path: String,
        /// Error description.
        details: String,
    },
}

impl From<VfsError> for ChatError {
    fn from(err: VfsError) -> Self {
        Self::Internal {
            details: format!("{err}"),
        }
    }
}

/// Strongly typed response returned by [`serve_asset`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServedAsset {
    /// HTTP status code (e.g. 200, 404).
    pub status_code: u16,
    /// MIME Content-Type header with charset.
    pub mime_type: String,
    /// Response headers (e.g. CSP, CORS, Cache-Control).
    pub headers: Vec<(String, String)>,
    /// Raw payload bytes.
    pub body: Vec<u8>,
}

/// Feature injection options for HTML assets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HtmlInjectionOptions {
    /// Whether to auto-inject mobile viewport `<meta>` tag into HTML.
    pub auto_inject_mobile_viewport: bool,
    /// Whether to auto-inject touch-action normalization CSS.
    pub auto_inject_touch_action: bool,
    /// Whether to auto-inject `window.__flm_observer` telemetry shim.
    pub auto_inject_telemetry: bool,
}

impl Default for HtmlInjectionOptions {
    fn default() -> Self {
        Self {
            auto_inject_mobile_viewport: true,
            auto_inject_touch_action: true,
            auto_inject_telemetry: true,
        }
    }
}

/// Configuration options for the VFS asset server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VfsConfig {
    /// Base directory for app-local workspaces (`<app_data_dir>/workspaces/`).
    pub workspace_root: PathBuf,
    /// Whether running in anonymous volatile RAM-only mode.
    pub anonymous_mode: bool,
    /// Whether to attach standard Content-Security-Policy headers.
    pub enable_csp: bool,
    /// HTML feature injection options.
    pub injections: HtmlInjectionOptions,
}

impl Default for VfsConfig {
    fn default() -> Self {
        Self {
            workspace_root: PathBuf::from("workspaces"),
            anonymous_mode: false,
            enable_csp: true,
            injections: HtmlInjectionOptions::default(),
        }
    }
}

impl VfsConfig {
    /// Creates a new `VfsConfig` rooted at `workspace_root`.
    #[must_use]
    pub fn new(workspace_root: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            ..Self::default()
        }
    }

    /// Configures anonymous RAM-only mode.
    #[must_use]
    pub const fn with_anonymous_mode(mut self, anonymous: bool) -> Self {
        self.anonymous_mode = anonymous;
        self
    }
}

/// Key identifying a project asset buffer `(project_id, relative_path)`.
pub type BufferKey = (String, String);
/// Value holding asset payload bytes and MIME content-type `(bytes, mime_type)`.
pub type BufferEntry = (Vec<u8>, String);
/// Thread-safe map holding RAM buffers.
pub type BufferMap = HashMap<BufferKey, BufferEntry>;

/// Thread-safe in-memory volatile asset store for Anonymous mode.
#[derive(Debug, Clone, Default)]
pub struct RamAssetStore {
    buffers: Arc<RwLock<BufferMap>>,
}

impl RamAssetStore {
    /// Creates a new empty `RamAssetStore`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffers: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Stores an asset in volatile RAM buffer memory.
    pub fn put(
        &self,
        project_id: impl Into<String>,
        relative_path: impl Into<String>,
        data: Vec<u8>,
        mime_type: impl Into<String>,
    ) {
        let key = (
            project_id.into(),
            sanitize_relative_key(&relative_path.into()),
        );
        match self.buffers.write() {
            Ok(mut map) => {
                map.insert(key, (data, mime_type.into()));
            }
            Err(err) => {
                tracing::error!("failed acquiring write lock on RamAssetStore: {err}");
            }
        }
    }

    /// Retrieves an asset from volatile RAM buffer memory.
    #[must_use]
    pub fn get(&self, project_id: &str, relative_path: &str) -> Option<(Vec<u8>, String)> {
        let key = (project_id.to_owned(), sanitize_relative_key(relative_path));
        match self.buffers.read() {
            Ok(map) => map.get(&key).cloned(),
            Err(err) => {
                tracing::error!("failed acquiring read lock on RamAssetStore: {err}");
                None
            }
        }
    }

    /// Removes an asset from volatile RAM buffer memory.
    pub fn remove(&self, project_id: &str, relative_path: &str) -> bool {
        let key = (project_id.to_owned(), sanitize_relative_key(relative_path));
        match self.buffers.write() {
            Ok(mut map) => map.remove(&key).is_some(),
            Err(err) => {
                tracing::error!("failed acquiring write lock on RamAssetStore: {err}");
                false
            }
        }
    }

    /// Clears all volatile RAM buffers (wiped immediately on anonymous session close).
    pub fn clear(&self) {
        match self.buffers.write() {
            Ok(mut map) => {
                map.clear();
            }
            Err(err) => {
                tracing::error!("failed acquiring write lock on RamAssetStore: {err}");
            }
        }
    }
}

fn sanitize_relative_key(path: &str) -> String {
    path.trim_start_matches('/').to_owned()
}

/// Parses an `flm-sandbox://` or `https://flm-sandbox.local/` URI into `(project_id, relative_path)`.
///
/// # Errors
///
/// Returns [`VfsError::InvalidUri`] if format is invalid, or [`VfsError::PathEscape`] on traversal.
pub fn parse_sandbox_uri(raw_uri: &str) -> Result<(String, String), VfsError> {
    let trimmed = raw_uri.trim();
    if trimmed.contains('\0') {
        return Err(VfsError::NullByteDetected(trimmed.to_owned()));
    }

    let uri_body = if let Some(stripped) = trimmed.strip_prefix("flm-sandbox://") {
        stripped
    } else if let Some(stripped) = trimmed.strip_prefix("https://flm-sandbox.local/") {
        stripped
    } else if let Some(stripped) = trimmed.strip_prefix("http://flm-sandbox.local/") {
        stripped
    } else {
        return Err(VfsError::InvalidUri {
            uri: trimmed.to_owned(),
            details: "URI must begin with 'flm-sandbox://' or 'https://flm-sandbox.local/'"
                .to_owned(),
        });
    };

    let parts: Vec<&str> = uri_body.splitn(2, '/').collect();
    let project_id_raw = match parts.first() {
        Some(first) => first.trim(),
        None => "",
    };
    let rel_path_raw = match parts.get(1) {
        Some(second) => second.trim(),
        None => "index.html",
    };

    let project_id = project_id_raw
        .strip_prefix("project-")
        .unwrap_or(project_id_raw);
    if project_id.is_empty() {
        return Err(VfsError::InvalidUri {
            uri: trimmed.to_owned(),
            details: "missing project identifier in sandbox URI".to_owned(),
        });
    }
    if project_id == "."
        || project_id == ".."
        || project_id.contains('/')
        || project_id.contains('\\')
    {
        return Err(VfsError::PathEscape {
            path: project_id.to_owned(),
            reason: "invalid or traversal project identifier in sandbox URI".to_owned(),
        });
    }

    let clean_path = if rel_path_raw.is_empty() {
        "index.html"
    } else {
        rel_path_raw
    };

    validate_confinement_components(clean_path)?;
    let clean_path = clean_path.trim_start_matches('/');
    let clean_path = if clean_path.is_empty() {
        "index.html"
    } else {
        clean_path
    };
    validate_confinement_components(clean_path)?;
    Ok((project_id.to_owned(), clean_path.to_owned()))
}

fn validate_confinement_components(path: &str) -> Result<(), VfsError> {
    if path.contains('\\') {
        return Err(VfsError::PathEscape {
            path: path.to_owned(),
            reason: "backslash separator is forbidden in sandbox URI path".to_owned(),
        });
    }
    let p = Path::new(path);
    for component in p.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(VfsError::PathEscape {
                    path: path.to_owned(),
                    reason: "directory traversal or root/prefix component is forbidden".to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// File extension constant for HTML.
pub const EXT_HTML: &str = "html";
/// File extension constant for HTM.
pub const EXT_HTM: &str = "htm";
/// File extension constant for JavaScript.
pub const EXT_JS: &str = "js";
/// File extension constant for JavaScript module.
pub const EXT_MJS: &str = "mjs";
/// File extension constant for CSS.
pub const EXT_CSS: &str = "css";
/// File extension constant for JSON.
pub const EXT_JSON: &str = "json";
/// File extension constant for SVG.
pub const EXT_SVG: &str = "svg";
/// File extension constant for PNG.
pub const EXT_PNG: &str = "png";
/// File extension constant for JPG.
pub const EXT_JPG: &str = "jpg";
/// File extension constant for JPEG.
pub const EXT_JPEG: &str = "jpeg";
/// File extension constant for GIF.
pub const EXT_GIF: &str = "gif";
/// File extension constant for WEBP.
pub const EXT_WEBP: &str = "webp";
/// File extension constant for WebAssembly.
pub const EXT_WASM: &str = "wasm";
/// File extension constant for Markdown.
pub const EXT_MD: &str = "md";
/// File extension constant for plain text.
pub const EXT_TXT: &str = "txt";

/// MIME type for UTF-8 HTML.
pub const MIME_TEXT_HTML_UTF8: &str = "text/html; charset=utf-8";
/// MIME type for UTF-8 JavaScript.
pub const MIME_APPLICATION_JAVASCRIPT_UTF8: &str = "application/javascript; charset=utf-8";
/// MIME type for UTF-8 CSS.
pub const MIME_TEXT_CSS_UTF8: &str = "text/css; charset=utf-8";
/// MIME type for JSON.
pub const MIME_APPLICATION_JSON: &str = "application/json";
/// MIME type for SVG images.
pub const MIME_IMAGE_SVG: &str = "image/svg+xml";
/// MIME type for PNG images.
pub const MIME_IMAGE_PNG: &str = "image/png";
/// MIME type for JPEG images.
pub const MIME_IMAGE_JPEG: &str = "image/jpeg";
/// MIME type for GIF images.
pub const MIME_IMAGE_GIF: &str = "image/gif";
/// MIME type for WEBP images.
pub const MIME_IMAGE_WEBP: &str = "image/webp";
/// MIME type for WebAssembly binaries.
pub const MIME_APPLICATION_WASM: &str = "application/wasm";
/// MIME type for UTF-8 plain text.
pub const MIME_TEXT_PLAIN_UTF8: &str = "text/plain; charset=utf-8";
/// MIME type for generic octet-stream binary payloads.
pub const MIME_APPLICATION_OCTET_STREAM: &str = "application/octet-stream";

/// Detects standard MIME content-type string from a file path or extension.
#[must_use]
pub fn detect_mime_type(path: &str) -> &'static str {
    let ext = Path::new(path)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some(EXT_HTML | EXT_HTM) => MIME_TEXT_HTML_UTF8,
        Some(EXT_JS | EXT_MJS) => MIME_APPLICATION_JAVASCRIPT_UTF8,
        Some(EXT_CSS) => MIME_TEXT_CSS_UTF8,
        Some(EXT_JSON) => MIME_APPLICATION_JSON,
        Some(EXT_SVG) => MIME_IMAGE_SVG,
        Some(EXT_PNG) => MIME_IMAGE_PNG,
        Some(EXT_JPG | EXT_JPEG) => MIME_IMAGE_JPEG,
        Some(EXT_GIF) => MIME_IMAGE_GIF,
        Some(EXT_WEBP) => MIME_IMAGE_WEBP,
        Some(EXT_WASM) => MIME_APPLICATION_WASM,
        Some(EXT_MD | EXT_TXT) => MIME_TEXT_PLAIN_UTF8,
        _ => MIME_APPLICATION_OCTET_STREAM,
    }
}

/// Injects mobile viewport `<meta>` tag into HTML if not already present.
#[must_use]
pub fn inject_mobile_viewport(html: &str) -> String {
    if html.contains("name=\"viewport\"") || html.contains("name='viewport'") {
        return html.to_owned();
    }

    if let Some(pos) = html.find("<head>") {
        let insert_idx = pos + "<head>".len();
        format!(
            "{}\n  {}\n{}",
            &html[..insert_idx],
            VIEWPORT_META_TAG,
            &html[insert_idx..]
        )
    } else if let Some(pos) = html.find("<HEAD>") {
        let insert_idx = pos + "<HEAD>".len();
        format!(
            "{}\n  {}\n{}",
            &html[..insert_idx],
            VIEWPORT_META_TAG,
            &html[insert_idx..]
        )
    } else {
        format!("{VIEWPORT_META_TAG}\n{html}")
    }
}

/// Injects touch-action normalization CSS into HTML.
#[must_use]
pub fn inject_touch_action_css(html: &str) -> String {
    if html.contains("id=\"flm-touch-action\"") {
        return html.to_owned();
    }

    if let Some(pos) = html.find("</head>") {
        format!("{}\n  {}\n{}", &html[..pos], TOUCH_ACTION_CSS, &html[pos..])
    } else if let Some(pos) = html.find("</HEAD>") {
        format!("{}\n  {}\n{}", &html[..pos], TOUCH_ACTION_CSS, &html[pos..])
    } else {
        format!("{TOUCH_ACTION_CSS}\n{html}")
    }
}

/// Injects `window.__flm_observer` telemetry shim into HTML.
#[must_use]
pub fn inject_telemetry_shim(html: &str) -> String {
    if html.contains("__flm_observer") {
        return html.to_owned();
    }

    let script_tag =
        format!("<script id=\"flm-observer-shim\">\n{OBSERVER_TELEMETRY_SHIM_JS}\n</script>");
    if let Some(pos) = html.find("<head>") {
        let insert_idx = pos + "<head>".len();
        format!(
            "{}\n  {}\n{}",
            &html[..insert_idx],
            script_tag,
            &html[insert_idx..]
        )
    } else if let Some(pos) = html.find("<HEAD>") {
        let insert_idx = pos + "<HEAD>".len();
        format!(
            "{}\n  {}\n{}",
            &html[..insert_idx],
            script_tag,
            &html[insert_idx..]
        )
    } else {
        format!("{script_tag}\n{html}")
    }
}

/// Prepares full sandboxed HTML payload with viewport, touch-action, and telemetry shims.
#[must_use]
pub fn prepare_sandboxed_html(
    html: &str,
    inject_viewport: bool,
    inject_touch: bool,
    inject_telemetry: bool,
) -> String {
    let mut out = html.to_owned();
    if inject_viewport {
        out = inject_mobile_viewport(&out);
    }
    if inject_telemetry {
        out = inject_telemetry_shim(&out);
    }
    if inject_touch {
        out = inject_touch_action_css(&out);
    }
    out
}

fn build_response_headers(mime_type: &str, enable_csp: bool) -> Vec<(String, String)> {
    let mut headers = vec![
        ("Content-Type".to_owned(), mime_type.to_owned()),
        ("Access-Control-Allow-Origin".to_owned(), "*".to_owned()),
        (
            "Access-Control-Allow-Methods".to_owned(),
            "GET, HEAD, OPTIONS".to_owned(),
        ),
        ("X-Content-Type-Options".to_owned(), "nosniff".to_owned()),
        (
            "Cache-Control".to_owned(),
            "no-cache, no-store, must-revalidate".to_owned(),
        ),
    ];
    if enable_csp && mime_type.starts_with("text/html") {
        headers.push((
            "Content-Security-Policy".to_owned(),
            DEFAULT_SANDBOX_CSP.to_owned(),
        ));
    }
    headers
}

fn read_confined_workspace_asset(
    config: &VfsConfig,
    ram_store: Option<&RamAssetStore>,
    project_id: &str,
    relative_path: &str,
) -> Result<Vec<u8>, VfsError> {
    let project_dir = config.workspace_root.join(project_id);
    let asset_path = project_dir.join(relative_path);

    match fs::canonicalize(&asset_path) {
        Ok(canonical_asset) => {
            let canonical_root =
                fs::canonicalize(&config.workspace_root).map_err(|err| VfsError::IoError {
                    path: config.workspace_root.display().to_string(),
                    details: format!("{err}"),
                })?;
            let canonical_project = canonical_root.join(project_id);
            if !canonical_asset.starts_with(&canonical_root)
                || !canonical_asset.starts_with(&canonical_project)
            {
                return Err(VfsError::PathEscape {
                    path: asset_path.display().to_string(),
                    reason: "resolved asset path escapes workspace root confinement".to_owned(),
                });
            }
            fs::read(&canonical_asset).map_err(|err| VfsError::IoError {
                path: asset_path.display().to_string(),
                details: format!("{err}"),
            })
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if let Some(store) = ram_store
                && let Some((data, _)) = store.get(project_id, relative_path)
            {
                Ok(data)
            } else {
                Err(VfsError::NotFound {
                    project_id: project_id.to_owned(),
                    relative_path: relative_path.to_owned(),
                })
            }
        }
        Err(err) => Err(VfsError::IoError {
            path: asset_path.display().to_string(),
            details: format!("{err}"),
        }),
    }
}

/// Resolves and serves an asset from the canonical workspace or volatile RAM buffer.
///
/// # Errors
///
/// Returns [`VfsError`] if the URI is invalid, asset not found, or access escapes sandbox.
pub fn serve_asset(
    config: &VfsConfig,
    ram_store: Option<&RamAssetStore>,
    raw_uri: &str,
) -> Result<ServedAsset, VfsError> {
    let (project_id, relative_path) = parse_sandbox_uri(raw_uri)?;
    let mime_type = detect_mime_type(&relative_path);

    if config.anonymous_mode {
        if let Some(store) = ram_store
            && let Some((data, stored_mime)) = store.get(&project_id, &relative_path)
        {
            let effective_mime = if stored_mime.is_empty() {
                mime_type.to_owned()
            } else {
                stored_mime
            };
            let body = if effective_mime.starts_with("text/html") {
                let html_str = String::from_utf8_lossy(&data);
                let transformed = prepare_sandboxed_html(
                    &html_str,
                    config.injections.auto_inject_mobile_viewport,
                    config.injections.auto_inject_touch_action,
                    config.injections.auto_inject_telemetry,
                );
                transformed.into_bytes()
            } else {
                data
            };
            return Ok(ServedAsset {
                status_code: 200,
                mime_type: effective_mime.clone(),
                headers: build_response_headers(&effective_mime, config.enable_csp),
                body,
            });
        }
        return Err(VfsError::NotFound {
            project_id,
            relative_path,
        });
    }

    let resolved_bytes =
        read_confined_workspace_asset(config, ram_store, &project_id, &relative_path)?;

    let body = if mime_type.starts_with("text/html") {
        let html_str = String::from_utf8_lossy(&resolved_bytes);
        let transformed = prepare_sandboxed_html(
            &html_str,
            config.injections.auto_inject_mobile_viewport,
            config.injections.auto_inject_touch_action,
            config.injections.auto_inject_telemetry,
        );
        transformed.into_bytes()
    } else {
        resolved_bytes
    };

    Ok(ServedAsset {
        status_code: 200,
        mime_type: mime_type.to_owned(),
        headers: build_response_headers(mime_type, config.enable_csp),
        body,
    })
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::{VfsConfig, serve_asset};
    use super::{VfsError, parse_sandbox_uri};

    #[test]
    fn test_parse_sandbox_uri_rejects_traversal_and_double_slash_absolute_path() {
        for bad_uri in [
            "flm-sandbox://myproj//etc/passwd",
            "flm-sandbox://../secret.txt",
            "flm-sandbox://./secret.txt",
            "flm-sandbox://project-../secret.txt",
            "flm-sandbox://myproj/../etc/passwd",
            "flm-sandbox://myproj/a/../../etc/passwd",
            "flm-sandbox://my\\proj/index.html",
            "flm-sandbox://myproj/..\\secret.txt",
        ] {
            let res = parse_sandbox_uri(bad_uri);
            assert!(
                matches!(res, Err(VfsError::PathEscape { .. })),
                "expected PathEscape for '{bad_uri}', got {res:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_serve_asset_blocks_symlink_escape() {
        let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir failed: {e}"));
        let outside_file = tmp.path().join("outside_secret.txt");
        std::fs::write(&outside_file, b"top-secret")
            .unwrap_or_else(|e| panic!("write outside_file failed: {e}"));

        let workspace_root = tmp.path().join("workspaces");
        let proj_dir = workspace_root.join("myproj");
        std::fs::create_dir_all(&proj_dir).unwrap_or_else(|e| panic!("create_dir_all failed: {e}"));

        let symlink_path = proj_dir.join("leak.txt");
        std::os::unix::fs::symlink(&outside_file, &symlink_path)
            .unwrap_or_else(|e| panic!("symlink failed: {e}"));

        let cfg = VfsConfig::new(&workspace_root);
        let res = serve_asset(&cfg, None, "flm-sandbox://myproj/leak.txt");
        assert!(
            matches!(res, Err(VfsError::PathEscape { .. })),
            "expected symlink escape to be rejected with PathEscape, got {res:?}"
        );
    }
}
