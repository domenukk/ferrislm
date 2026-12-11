#![forbid(unsafe_code)]
//! Web Sandbox backend preferences (`WebSandboxConfig`, `WebSandboxBackendRegistry`) and JS host API hooks (`Track L136.A.1`).
//!
//! Provides platform-independent custom JavaScript host API hooks (`WebSandboxJsHookRegistry`,
//! `window.flmHost.invoke`) (`Track L136.B.1`).
//! Normative Reference: `docs/design/web_sandbox_and_browser.md` §6–§7.

use std::{
    collections::HashMap,
    fmt,
    path::Path,
    sync::{Arc, LazyLock, RwLock},
};

use serde::{Deserialize, Serialize};

use crate::tools::{
    webview::{DomSnapshot, WebViewSession},
    webview_backend::{
        EmbeddedDomSandboxBackend, PlaywrightBrowserBackend, WebSandboxBackend,
        WebSandboxBackendKind, WebSandboxSecurityPolicy,
    },
};

/// User-selected backend preference for the cross-platform Web Sandbox (`docs/design/web_sandbox_and_browser.md` §6.1).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum WebSandboxBackendPreference {
    /// Automatically select the optimal available backend for the host platform:
    /// - Flutter Web (`wasm32`): `WebIframeSrcDoc`
    /// - Android / iOS: `NativePlatformWebView`
    /// - Desktop / CLI: `PlaywrightHeadless` if configured/discovered, else `EmbeddedDomEngine`.
    #[default]
    Auto,
    /// Force local Playwright / Headless Chromium (`PlaywrightBrowserBackend`).
    PlaywrightHeadless,
    /// Force native OS `WebView` (`WKWebView` / Android `WebView` / Desktop `WebView`).
    NativePlatformWebView,
    /// Force HTML5 `<iframe sandbox srcdoc>` (`Flutter Web`).
    WebIframeSrcDoc,
    /// Force the in-built deterministic pure-Rust DOM/JS engine (`EmbeddedDomSandboxBackend`).
    EmbeddedDomEngine,
}

impl WebSandboxBackendPreference {
    /// Returns the canonical `snake_case` wire identifier for this preference.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::PlaywrightHeadless => "playwright_headless",
            Self::NativePlatformWebView => "native_platform_webview",
            Self::WebIframeSrcDoc => "web_iframe_srcdoc",
            Self::EmbeddedDomEngine => "embedded_dom_engine",
        }
    }

    /// Parses a wire string into a [`WebSandboxBackendPreference`], defaulting to [`Self::Auto`].
    #[must_use]
    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "playwright_headless" | "playwright" | "chromium" | "headless" => {
                Self::PlaywrightHeadless
            }
            "native_platform_webview" | "native_webview" | "webview" => Self::NativePlatformWebView,
            "web_iframe_srcdoc" | "iframe" | "srcdoc" => Self::WebIframeSrcDoc,
            "embedded_dom_engine" | "embedded_dom" | "embedded" | "in_built" => {
                Self::EmbeddedDomEngine
            }
            _ => Self::Auto,
        }
    }
}

const fn default_true() -> bool {
    true
}

/// User configuration for `[sandbox.web]` (`docs/design/web_sandbox_and_browser.md` §6.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct WebSandboxConfig {
    /// User-selected backend preference (`auto`, `playwright_headless`, `native_platform_webview`,
    /// `web_iframe_srcdoc`, `embedded_dom_engine`).
    pub backend_mode: WebSandboxBackendPreference,
    /// Optional explicit path to a local Chromium, Chrome, or Playwright executable.
    pub playwright_executable_path: Option<String>,
    /// Optional Chrome `DevTools` Protocol (CDP) WebSocket or HTTP endpoint (`ws://127.0.0.1:9222/...`)
    /// to attach to an existing user-managed browser instance on Desktop.
    pub cdp_endpoint: Option<String>,
    /// Optional persistent Chromium user profile directory (`--user-data-dir`) so cookies,
    /// `localStorage`, and multi-tab state persist across consecutive turns (`Track L138.D.1`).
    #[serde(default)]
    pub user_data_dir: Option<std::path::PathBuf>,
    /// Whether arbitrary agent JavaScript evaluation (`WebViewAction::Evaluate`) is permitted.
    #[serde(default = "default_true")]
    pub allow_js_eval: bool,
    /// Whether navigation to non-loopback external `http(s)://` URLs is permitted.
    #[serde(default = "default_true")]
    pub allow_external_navigation: bool,
    /// Whether custom host JavaScript APIs (`window.flmHost.invoke(...)`) are exposed to sandboxed pages.
    #[serde(default = "default_true")]
    pub allow_custom_host_apis: bool,
    /// Custom JavaScript initialization snippets or hook scripts injected into every sandboxed page load.
    #[serde(default)]
    pub custom_init_scripts: Vec<String>,
}

impl Default for WebSandboxConfig {
    fn default() -> Self {
        Self {
            backend_mode: WebSandboxBackendPreference::Auto,
            playwright_executable_path: None,
            cdp_endpoint: None,
            user_data_dir: None,
            allow_js_eval: true,
            allow_external_navigation: true,
            allow_custom_host_apis: true,
            custom_init_scripts: Vec::new(),
        }
    }
}

impl WebSandboxConfig {
    /// Creates a new default [`WebSandboxConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the [`WebSandboxBackendPreference`].
    #[must_use]
    pub const fn with_backend_mode(mut self, mode: WebSandboxBackendPreference) -> Self {
        self.backend_mode = mode;
        self
    }

    /// Sets an explicit Chromium / Playwright executable path.
    #[must_use]
    pub fn with_playwright_executable_path(mut self, path: impl Into<String>) -> Self {
        self.playwright_executable_path = Some(path.into());
        self
    }

    /// Sets an explicit CDP WebSocket or HTTP endpoint (`ws://127.0.0.1:9222/...`).
    #[must_use]
    pub fn with_cdp_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.cdp_endpoint = Some(endpoint.into());
        self
    }

    /// Sets a persistent browser user profile directory (`--user-data-dir`) (`Track L138.D.1`).
    #[must_use]
    pub fn with_user_data_dir(mut self, dir: impl Into<std::path::PathBuf>) -> Self {
        self.user_data_dir = Some(dir.into());
        self
    }

    /// Sets whether arbitrary JS evaluation is permitted.
    #[must_use]
    pub const fn with_allow_js_eval(mut self, allow: bool) -> Self {
        self.allow_js_eval = allow;
        self
    }

    /// Sets whether external `http(s)://` navigation is permitted.
    #[must_use]
    pub const fn with_allow_external_navigation(mut self, allow: bool) -> Self {
        self.allow_external_navigation = allow;
        self
    }

    /// Sets whether custom host JS APIs (`window.flmHost.invoke`) are permitted.
    #[must_use]
    pub const fn with_allow_custom_host_apis(mut self, allow: bool) -> Self {
        self.allow_custom_host_apis = allow;
        self
    }

    /// Sets custom JS initialization scripts injected into every page load.
    #[must_use]
    pub fn with_custom_init_scripts(mut self, scripts: Vec<String>) -> Self {
        self.custom_init_scripts = scripts;
        self
    }

    /// Derives a [`WebSandboxSecurityPolicy`] from this configuration.
    #[must_use]
    pub const fn to_security_policy(&self) -> WebSandboxSecurityPolicy {
        WebSandboxSecurityPolicy {
            allow_js_eval: self.allow_js_eval,
            allow_external_navigation: self.allow_external_navigation,
            allow_local_workspace: true,
        }
    }

    /// Converts a [`flm_config::WebSandboxTomlConfig`] reference into a [`WebSandboxConfig`].
    #[must_use]
    pub fn from_toml_config(cfg: &flm_config::WebSandboxTomlConfig) -> Self {
        Self::from(cfg)
    }

    /// Converts this [`WebSandboxConfig`] into a [`flm_config::WebSandboxTomlConfig`].
    #[must_use]
    pub fn to_toml_config(&self) -> flm_config::WebSandboxTomlConfig {
        flm_config::WebSandboxTomlConfig::from(self)
    }
}

/// Type alias for [`crate::tools::webview::WebViewInspectTool`] (`L147.A.1`).
pub type WebviewTool = crate::tools::webview::WebViewInspectTool;

impl From<flm_config::WebSandboxBackendModeConfig> for WebSandboxBackendPreference {
    fn from(mode: flm_config::WebSandboxBackendModeConfig) -> Self {
        match mode {
            flm_config::WebSandboxBackendModeConfig::Auto => Self::Auto,
            flm_config::WebSandboxBackendModeConfig::PureRustHtmlDom => Self::EmbeddedDomEngine,
            flm_config::WebSandboxBackendModeConfig::CdpChrome
            | flm_config::WebSandboxBackendModeConfig::Playwright => Self::PlaywrightHeadless,
            flm_config::WebSandboxBackendModeConfig::NativePlatformWebView => {
                Self::NativePlatformWebView
            }
            flm_config::WebSandboxBackendModeConfig::WebIframeSrcDoc => Self::WebIframeSrcDoc,
        }
    }
}

impl From<&flm_config::WebSandboxBackendModeConfig> for WebSandboxBackendPreference {
    fn from(mode: &flm_config::WebSandboxBackendModeConfig) -> Self {
        Self::from(*mode)
    }
}

impl From<WebSandboxBackendPreference> for flm_config::WebSandboxBackendModeConfig {
    fn from(pref: WebSandboxBackendPreference) -> Self {
        match pref {
            WebSandboxBackendPreference::Auto => Self::Auto,
            WebSandboxBackendPreference::EmbeddedDomEngine => Self::PureRustHtmlDom,
            WebSandboxBackendPreference::PlaywrightHeadless => Self::Playwright,
            WebSandboxBackendPreference::NativePlatformWebView => Self::NativePlatformWebView,
            WebSandboxBackendPreference::WebIframeSrcDoc => Self::WebIframeSrcDoc,
        }
    }
}

impl From<&WebSandboxBackendPreference> for flm_config::WebSandboxBackendModeConfig {
    fn from(pref: &WebSandboxBackendPreference) -> Self {
        Self::from(*pref)
    }
}

impl From<&flm_config::WebSandboxTomlConfig> for WebSandboxConfig {
    fn from(cfg: &flm_config::WebSandboxTomlConfig) -> Self {
        Self {
            backend_mode: WebSandboxBackendPreference::from(cfg.backend_mode),
            playwright_executable_path: cfg.playwright_executable_path.clone(),
            cdp_endpoint: cfg.cdp_endpoint.clone(),
            user_data_dir: cfg.user_data_dir.as_ref().map(std::path::PathBuf::from),
            allow_js_eval: cfg.allow_js_eval,
            allow_external_navigation: cfg.allow_external_navigation,
            allow_custom_host_apis: cfg.allow_custom_host_apis,
            custom_init_scripts: cfg.custom_init_scripts.clone(),
        }
    }
}

impl From<flm_config::WebSandboxTomlConfig> for WebSandboxConfig {
    fn from(cfg: flm_config::WebSandboxTomlConfig) -> Self {
        Self::from(&cfg)
    }
}

impl From<&WebSandboxConfig> for flm_config::WebSandboxTomlConfig {
    fn from(cfg: &WebSandboxConfig) -> Self {
        let backend_mode = match cfg.backend_mode {
            WebSandboxBackendPreference::Auto => flm_config::WebSandboxBackendModeConfig::Auto,
            WebSandboxBackendPreference::EmbeddedDomEngine => {
                flm_config::WebSandboxBackendModeConfig::PureRustHtmlDom
            }
            WebSandboxBackendPreference::PlaywrightHeadless => {
                if cfg.cdp_endpoint.is_some() && cfg.playwright_executable_path.is_none() {
                    flm_config::WebSandboxBackendModeConfig::CdpChrome
                } else {
                    flm_config::WebSandboxBackendModeConfig::Playwright
                }
            }
            WebSandboxBackendPreference::NativePlatformWebView => {
                flm_config::WebSandboxBackendModeConfig::NativePlatformWebView
            }
            WebSandboxBackendPreference::WebIframeSrcDoc => {
                flm_config::WebSandboxBackendModeConfig::WebIframeSrcDoc
            }
        };
        Self {
            backend_mode,
            cdp_endpoint: cfg.cdp_endpoint.clone(),
            user_data_dir: cfg
                .user_data_dir
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            playwright_executable_path: cfg.playwright_executable_path.clone(),
            custom_init_scripts: cfg.custom_init_scripts.clone(),
            allow_js_eval: cfg.allow_js_eval,
            allow_external_navigation: cfg.allow_external_navigation,
            allow_custom_host_apis: cfg.allow_custom_host_apis,
        }
    }
}

impl From<WebSandboxConfig> for flm_config::WebSandboxTomlConfig {
    fn from(cfg: WebSandboxConfig) -> Self {
        Self::from(&cfg)
    }
}

/// Specification for a platform-independent custom JavaScript host API hook (`docs/design/web_sandbox_and_browser.md` §7.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebSandboxJsHookSpec {
    /// Canonical namespace and method name (e.g. `"workspace.Echo"`, `"kv.get"`, `"notes.save"`).
    pub api_name: String,
    /// Human- and agent-readable description of the host API.
    #[serde(default)]
    pub description: String,
    /// Optional JavaScript snippet injected on page load to expose ergonomic domain wrappers
    /// (e.g. `window.myApi = { get: (k) => window.flmHost.invoke("kv.get", { key: k }) };`).
    #[serde(default)]
    pub js_wrapper_script: Option<String>,
    /// Whether invoking this hook requires `allow_js_eval` (`Permission::Exec`).
    #[serde(default)]
    pub requires_exec_permission: bool,
}

impl WebSandboxJsHookSpec {
    /// Creates a new [`WebSandboxJsHookSpec`] for `api_name`.
    #[must_use]
    pub fn new(api_name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            api_name: api_name.into(),
            description: description.into(),
            js_wrapper_script: None,
            requires_exec_permission: false,
        }
    }

    /// Attaches an optional JS wrapper snippet injected into sandboxed pages.
    #[must_use]
    pub fn with_js_wrapper(mut self, script: impl Into<String>) -> Self {
        self.js_wrapper_script = Some(script.into());
        self
    }

    /// Marks whether this hook requires `allow_js_eval` permission.
    #[must_use]
    pub const fn with_requires_exec_permission(mut self, required: bool) -> Self {
        self.requires_exec_permission = required;
        self
    }
}

/// Trait implemented by host handlers invoked via `window.flmHost.invoke(apiName, args)`.
pub trait WebSandboxHostApiHandler: Send + Sync + fmt::Debug {
    /// Executes the host API `api_name` for `session_id` with structured JSON `args`.
    ///
    /// # Errors
    ///
    /// Returns an error string if the host API invocation fails or is rejected.
    fn invoke(
        &self,
        session_id: &str,
        api_name: &str,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, String>;
}

struct ClosureHostApiHandler<F> {
    func: F,
}

impl<F> fmt::Debug for ClosureHostApiHandler<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClosureHostApiHandler")
            .finish_non_exhaustive()
    }
}

impl<F> WebSandboxHostApiHandler for ClosureHostApiHandler<F>
where
    F: Fn(&str, &str, &serde_json::Value) -> Result<serde_json::Value, String>
        + Send
        + Sync
        + 'static,
{
    fn invoke(
        &self,
        session_id: &str,
        api_name: &str,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        (self.func)(session_id, api_name, args)
    }
}

#[derive(Debug, Clone)]
struct DeclarativeHostApiHandler {
    response_template: Option<serde_json::Value>,
}

#[derive(Debug, Clone, serde::Serialize)]
struct DeclarativeHostApiResponse<'a> {
    ok: bool,
    session_id: &'a str,
    api: &'a str,
    args: &'a serde_json::Value,
}

impl WebSandboxHostApiHandler for DeclarativeHostApiHandler {
    fn invoke(
        &self,
        session_id: &str,
        api_name: &str,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        if let Some(template) = &self.response_template {
            return Ok(interpolate_json_template(
                template, session_id, api_name, args,
            ));
        }
        serde_json::to_value(DeclarativeHostApiResponse {
            ok: true,
            session_id,
            api: api_name,
            args,
        })
        .map_err(|err| format!("failed serializing DeclarativeHostApiResponse: {err}"))
    }
}

fn interpolate_json_template(
    template: &serde_json::Value,
    session_id: &str,
    api_name: &str,
    args: &serde_json::Value,
) -> serde_json::Value {
    match template {
        serde_json::Value::String(s) => {
            let mut out = s
                .replace("{{session_id}}", session_id)
                .replace("{{api_name}}", api_name);
            if let Some(obj) = args.as_object() {
                for (k, v) in obj {
                    let placeholder = format!("{{{{{k}}}}}");
                    let replacement = match v {
                        serde_json::Value::String(sv) => sv.clone(),
                        other => other.to_string(),
                    };
                    out = out.replace(&placeholder, &replacement);
                }
            }
            serde_json::Value::String(out)
        }
        serde_json::Value::Object(map) => {
            let mut new_map = serde_json::Map::new();
            for (k, v) in map {
                new_map.insert(
                    k.clone(),
                    interpolate_json_template(v, session_id, api_name, args),
                );
            }
            serde_json::Value::Object(new_map)
        }
        serde_json::Value::Array(items) => serde_json::Value::Array(
            items
                .iter()
                .map(|item| interpolate_json_template(item, session_id, api_name, args))
                .collect(),
        ),
        other => other.clone(),
    }
}

#[derive(Debug, Clone)]
struct RegisteredHookEntry {
    spec: WebSandboxJsHookSpec,
    handler: Arc<dyn WebSandboxHostApiHandler>,
}

static SHARED_JS_HOOK_REGISTRY: LazyLock<WebSandboxJsHookRegistry> =
    LazyLock::new(WebSandboxJsHookRegistry::new);

/// Thread-safe registry of platform-independent JavaScript host API hooks (`window.flmHost.invoke`).
#[derive(Debug, Clone)]
pub struct WebSandboxJsHookRegistry {
    hooks: Arc<RwLock<HashMap<String, RegisteredHookEntry>>>,
    csrf_token: Arc<str>,
}

impl Default for WebSandboxJsHookRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for WebSandboxJsHookRegistry {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.hooks, &other.hooks)
    }
}

impl Eq for WebSandboxJsHookRegistry {}

impl WebSandboxJsHookRegistry {
    /// Creates a new empty [`WebSandboxJsHookRegistry`] with a fresh CSPRNG CSRF token.
    ///
    /// If CSPRNG initialization fails, stores an empty token so CSRF verification fails CLOSED.
    #[must_use]
    pub fn new() -> Self {
        let csrf_token = match crate::tools::webview_server_security::generate_server_csrf_token() {
            Ok(token) => Arc::from(token),
            Err(err) => {
                tracing::error!(
                    error = %err,
                    "CSPRNG failed generating webview CSRF token; failing closed with empty token"
                );
                Arc::from("")
            }
        };
        Self {
            hooks: Arc::new(RwLock::new(HashMap::new())),
            csrf_token,
        }
    }

    /// Returns the ephemeral CSPRNG CSRF token injected into [`Self::render_bootstrap_js`] (`SEC-12`).
    #[must_use]
    pub fn csrf_token(&self) -> &str {
        &self.csrf_token
    }

    /// Returns the process-wide shared [`WebSandboxJsHookRegistry`].
    #[must_use]
    pub fn shared() -> Self {
        SHARED_JS_HOOK_REGISTRY.clone()
    }

    /// Registers a custom [`WebSandboxHostApiHandler`] under `spec.api_name`.
    pub fn register_handler(
        &self,
        spec: WebSandboxJsHookSpec,
        handler: Arc<dyn WebSandboxHostApiHandler>,
    ) {
        match self.hooks.write() {
            Ok(mut guard) => {
                guard.insert(spec.api_name.clone(), RegisteredHookEntry { spec, handler });
            }
            Err(err) => {
                tracing::error!("failed write lock on WebSandboxJsHookRegistry: {err}");
            }
        }
    }

    /// Registers a closure-backed host API handler under `spec.api_name`.
    pub fn register_fn<F>(&self, spec: WebSandboxJsHookSpec, func: F)
    where
        F: Fn(&str, &str, &serde_json::Value) -> Result<serde_json::Value, String>
            + Send
            + Sync
            + 'static,
    {
        self.register_handler(spec, Arc::new(ClosureHostApiHandler { func }));
    }

    /// Registers or updates a declarative host API hook (used by `WebViewAction::RegisterJsHook`).
    ///
    /// If a Rust handler is already registered for `spec.api_name` and `response_template` is `None`,
    /// the existing handler is preserved while updating its [`WebSandboxJsHookSpec`] (`js_wrapper_script`,
    /// `description`).
    pub fn register_declarative(
        &self,
        spec: WebSandboxJsHookSpec,
        response_template: Option<serde_json::Value>,
    ) {
        match self.hooks.write() {
            Ok(mut guard) => {
                if response_template.is_none()
                    && let Some(existing) = guard.get_mut(&spec.api_name)
                {
                    if spec.js_wrapper_script.is_some() {
                        existing.spec.js_wrapper_script = spec.js_wrapper_script;
                    }
                    if !spec.description.is_empty() {
                        existing.spec.description = spec.description;
                    }
                    return;
                }
                let handler = Arc::new(DeclarativeHostApiHandler { response_template });
                guard.insert(spec.api_name.clone(), RegisteredHookEntry { spec, handler });
            }
            Err(err) => {
                tracing::error!("failed write lock on WebSandboxJsHookRegistry: {err}");
            }
        }
    }

    /// Removes a registered hook by `api_name`.
    pub fn unregister(&self, api_name: &str) -> bool {
        match self.hooks.write() {
            Ok(mut guard) => guard.remove(api_name).is_some(),
            Err(err) => {
                tracing::error!("failed write lock on WebSandboxJsHookRegistry: {err}");
                false
            }
        }
    }

    /// Returns a snapshot of all registered [`WebSandboxJsHookSpec`] descriptors.
    #[must_use]
    pub fn list_specs(&self) -> Vec<WebSandboxJsHookSpec> {
        match self.hooks.read() {
            Ok(guard) => {
                let mut specs: Vec<WebSandboxJsHookSpec> =
                    guard.values().map(|e| e.spec.clone()).collect();
                specs.sort_by(|a, b| a.api_name.cmp(&b.api_name));
                specs
            }
            Err(err) => {
                tracing::error!("failed read lock on WebSandboxJsHookRegistry: {err}");
                Vec::new()
            }
        }
    }

    /// Looks up the [`WebSandboxJsHookSpec`] for `api_name`.
    #[must_use]
    pub fn get_spec(&self, api_name: &str) -> Option<WebSandboxJsHookSpec> {
        match self.hooks.read() {
            Ok(guard) => guard.get(api_name).map(|e| e.spec.clone()),
            Err(err) => {
                tracing::error!("failed read lock on WebSandboxJsHookRegistry: {err}");
                None
            }
        }
    }

    /// Invokes a registered host API (`api_name`) with `args`.
    ///
    /// # Errors
    ///
    /// Returns an error string if the API is not registered or the handler fails.
    pub fn invoke(
        &self,
        session_id: &str,
        api_name: &str,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        self.invoke_with_policy(session_id, api_name, args, true, true)
    }

    /// Invokes a registered host API while enforcing `allow_custom_host_apis` and `allow_js_eval`.
    ///
    /// # Errors
    ///
    /// Returns an error string if policy forbids invocation, the API is unknown, or the handler fails.
    pub fn invoke_with_policy(
        &self,
        session_id: &str,
        api_name: &str,
        args: &serde_json::Value,
        allow_custom_host_apis: bool,
        allow_js_eval: bool,
    ) -> Result<serde_json::Value, String> {
        if !allow_custom_host_apis {
            return Err(format!(
                "PermissionDenied: custom host JavaScript API '{api_name}' (`window.flmHost.invoke`) is disabled by WebSandboxConfig (`allow_custom_host_apis = false`)"
            ));
        }
        let entry = match self.hooks.read() {
            Ok(guard) => guard.get(api_name).cloned(),
            Err(err) => {
                return Err(format!(
                    "failed read lock on WebSandboxJsHookRegistry: {err}"
                ));
            }
        };
        let Some(entry) = entry else {
            return Err(format!(
                "UnknownHostApi: host API '{api_name}' is not registered in WebSandboxJsHookRegistry"
            ));
        };
        if entry.spec.requires_exec_permission && !allow_js_eval {
            return Err(format!(
                "PermissionDenied: host API '{api_name}' requires JavaScript exec permission (`allow_js_eval = false`)"
            ));
        }
        entry.handler.invoke(session_id, api_name, args)
    }

    /// Renders the injected JavaScript bootstrap containing the ephemeral CSRF token and all registered `js_wrapper_script` snippets.
    #[must_use]
    pub fn render_bootstrap_js(&self) -> String {
        let specs = self.list_specs();
        let mut out = format!("window.__FLM_RPC_CSRF_TOKEN = '{}';\n", self.csrf_token);
        for spec in specs {
            if let Some(script) = spec.js_wrapper_script {
                let trimmed = script.trim();
                if !trimmed.is_empty() {
                    out.push_str(trimmed);
                    if !trimmed.ends_with(';') {
                        out.push(';');
                    }
                    out.push('\n');
                }
            }
        }
        out
    }

    /// Alias of [`Self::render_bootstrap_js`].
    #[must_use]
    pub fn render_injected_bootstrap_js(&self) -> String {
        self.render_bootstrap_js()
    }

    /// Resolves a custom JS wrapper invocation (such as `window.myApi.get("theme")` or
    /// `window.customVault.get("secret")`) against registered `js_wrapper_script` definitions,
    /// returning `(api_name, args_json)`.
    #[must_use]
    pub fn resolve_wrapper_call(&self, raw_expr: &str) -> Option<(String, serde_json::Value)> {
        let expr = raw_expr
            .trim()
            .strip_prefix("await ")
            .unwrap_or_else(|| raw_expr.trim())
            .trim();
        let open_paren = expr.find('(')?;
        let close_paren = expr.rfind(')')?;
        if close_paren < open_paren {
            return None;
        }
        let callee = expr[..open_paren].trim();
        let raw_arg_str = expr[open_paren + 1..close_paren].trim();
        let clean_callee = callee.strip_prefix("window.").unwrap_or(callee);

        for spec in self.list_specs() {
            let Some(wrapper) = spec.js_wrapper_script.as_deref() else {
                continue;
            };
            for (alias, arg_key) in extract_wrapper_aliases_and_arg_key(wrapper) {
                let clean_alias = alias.strip_prefix("window.").unwrap_or(&alias);
                if clean_callee == clean_alias {
                    let args_val = parse_wrapper_call_args(raw_arg_str, arg_key.as_deref());
                    return Some((spec.api_name, args_val));
                }
            }
        }
        None
    }
}

fn extract_wrapper_aliases_and_arg_key(wrapper: &str) -> Vec<(String, Option<String>)> {
    let mut results = Vec::new();
    let default_arg_key = extract_invoke_object_key(wrapper);

    // Pattern 1: `window.<ns> = { <method>: ... }`
    let mut search = wrapper;
    while let Some(win_idx) = search.find("window.") {
        let after_win = &search[win_idx + "window.".len()..];
        let ident_len = after_win
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .count();
        if ident_len == 0 {
            search = after_win;
            continue;
        }
        let ns = &after_win[..ident_len];
        let rest = after_win[ident_len..].trim_start();
        if let Some(after_eq) = rest.strip_prefix('=') {
            let rhs = after_eq.trim_start();
            if let Some(brace_body) = rhs.strip_prefix('{') {
                // Extract `<method>:` keys inside the object literal
                for part in brace_body.split(',') {
                    let trimmed = part.trim();
                    if let Some((method_cand, _after_colon)) = trimmed.split_once(':') {
                        let method = method_cand.trim();
                        if !method.is_empty()
                            && method
                                .chars()
                                .all(|c| c.is_ascii_alphanumeric() || c == '_')
                        {
                            results
                                .push((format!("window.{ns}.{method}"), default_arg_key.clone()));
                        }
                    }
                }
            } else {
                results.push((format!("window.{ns}"), default_arg_key.clone()));
            }
        } else if let Some(after_dot) = rest.strip_prefix('.') {
            let m_len = after_dot
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .count();
            if m_len > 0 {
                let method = &after_dot[..m_len];
                results.push((format!("window.{ns}.{method}"), default_arg_key.clone()));
            }
        }
        search = after_win;
    }
    results
}

fn extract_invoke_object_key(wrapper: &str) -> Option<String> {
    let invoke_idx = wrapper.find("flmHost.invoke(")?;
    let after_invoke = &wrapper[invoke_idx + "flmHost.invoke(".len()..];
    let brace_open = after_invoke.find('{')?;
    let brace_close = after_invoke[brace_open..].find('}')? + brace_open;
    let inner = after_invoke[brace_open + 1..brace_close].trim();
    let first_field = inner.split(',').next()?.trim();
    let key = match first_field.split_once(':') {
        Some((k, _v)) => k.trim().trim_matches(['"', '\'']),
        None => first_field.trim(),
    };
    if !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        Some(key.to_owned())
    } else {
        None
    }
}

fn parse_wrapper_call_args(raw_arg_str: &str, arg_key: Option<&str>) -> serde_json::Value {
    let trimmed = raw_arg_str.trim();
    if trimmed.is_empty() {
        return serde_json::Value::Object(serde_json::Map::new());
    }
    match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(parsed) if parsed.is_object() => return parsed,
        Ok(non_obj) => {
            tracing::trace!(
                ?non_obj,
                "wrapper argument is not a JSON object; falling back to string"
            );
        }
        Err(err) => {
            tracing::trace!(error = %err, "wrapper argument is not JSON; falling back to string");
        }
    }
    let unquoted = unquote_arg(trimmed);
    let key = arg_key.unwrap_or("key");
    let mut map = serde_json::Map::new();
    map.insert(key.to_owned(), serde_json::Value::String(unquoted));
    serde_json::Value::Object(map)
}

fn unquote_arg(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"'))
            || (t.starts_with('\'') && t.ends_with('\''))
            || (t.starts_with('`') && t.ends_with('`')))
    {
        t[1..t.len() - 1].to_owned()
    } else {
        t.to_owned()
    }
}

/// Platform `WebView` / `<iframe srcdoc>` bridge backend adapter.
///
/// Used when [`WebSandboxBackendPreference::NativePlatformWebView`] or
/// [`WebSandboxBackendPreference::WebIframeSrcDoc`] is explicitly selected in [`WebSandboxConfig`].
#[derive(Debug, Clone)]
pub struct PlatformBridgeSandboxBackend {
    kind: WebSandboxBackendKind,
    embedded: EmbeddedDomSandboxBackend,
}

impl PlatformBridgeSandboxBackend {
    /// Creates a new [`PlatformBridgeSandboxBackend`] with the specified `kind` and `embedded` engine.
    #[must_use]
    pub const fn new(kind: WebSandboxBackendKind, embedded: EmbeddedDomSandboxBackend) -> Self {
        Self { kind, embedded }
    }

    fn active_bridge(
        &self,
    ) -> Option<Arc<dyn crate::tools::webview_native_bridge::WebSandboxNativeBridge>> {
        if self.kind == WebSandboxBackendKind::NativePlatformWebView {
            crate::tools::webview_native_bridge::active_native_webview_bridge()
        } else {
            None
        }
    }
}

impl WebSandboxBackend for PlatformBridgeSandboxBackend {
    fn kind(&self) -> WebSandboxBackendKind {
        self.kind
    }

    fn load_html(
        &self,
        session: &mut WebViewSession,
        html: &str,
        workspace_root: Option<&Path>,
        entry_rel_path: Option<&str>,
    ) -> Result<DomSnapshot, String> {
        if let Some(bridge) = self.active_bridge() {
            return crate::tools::webview_native_bridge::native_load_html(
                &bridge,
                session,
                html,
                workspace_root,
                entry_rel_path,
            );
        }
        self.embedded
            .load_html(session, html, workspace_root, entry_rel_path)
    }

    fn navigate(
        &self,
        session: &mut WebViewSession,
        target: &str,
        workspace_root: Option<&Path>,
        policy: &WebSandboxSecurityPolicy,
    ) -> Result<DomSnapshot, String> {
        if let Some(bridge) = self.active_bridge() {
            return crate::tools::webview_native_bridge::native_navigate(
                &bridge,
                session,
                target,
                workspace_root,
                policy,
            );
        }
        self.embedded
            .navigate(session, target, workspace_root, policy)
    }

    fn click(
        &self,
        session: &mut WebViewSession,
        selector: Option<&str>,
        x: Option<f64>,
        y: Option<f64>,
        workspace_root: Option<&Path>,
    ) -> Result<DomSnapshot, String> {
        if let Some(bridge) = self.active_bridge() {
            return crate::tools::webview_native_bridge::native_click(
                &bridge, session, selector, x, y,
            );
        }
        self.embedded.click(session, selector, x, y, workspace_root)
    }

    fn input(
        &self,
        session: &mut WebViewSession,
        selector: &str,
        value: &str,
    ) -> Result<DomSnapshot, String> {
        if let Some(bridge) = self.active_bridge() {
            return crate::tools::webview_native_bridge::native_input(
                &bridge, session, selector, value,
            );
        }
        self.embedded.input(session, selector, value)
    }

    fn select(
        &self,
        session: &mut WebViewSession,
        selector: &str,
        value: &str,
    ) -> Result<DomSnapshot, String> {
        if let Some(bridge) = self.active_bridge() {
            return crate::tools::webview_native_bridge::native_select(
                &bridge, session, selector, value,
            );
        }
        self.embedded.select(session, selector, value)
    }

    fn scroll(
        &self,
        session: &mut WebViewSession,
        selector: Option<&str>,
        delta_x: f64,
        delta_y: f64,
    ) -> Result<DomSnapshot, String> {
        if let Some(bridge) = self.active_bridge() {
            return crate::tools::webview_native_bridge::native_scroll(
                &bridge, session, selector, delta_x, delta_y,
            );
        }
        self.embedded.scroll(session, selector, delta_x, delta_y)
    }

    fn press_key(
        &self,
        session: &mut WebViewSession,
        key: &str,
        selector: Option<&str>,
    ) -> Result<DomSnapshot, String> {
        if let Some(bridge) = self.active_bridge() {
            return crate::tools::webview_native_bridge::native_press_key(
                &bridge, session, key, selector,
            );
        }
        self.embedded.press_key(session, key, selector)
    }

    fn hover(&self, session: &mut WebViewSession, selector: &str) -> Result<DomSnapshot, String> {
        if let Some(bridge) = self.active_bridge() {
            return crate::tools::webview_native_bridge::native_hover(&bridge, session, selector);
        }
        self.embedded.hover(session, selector)
    }

    fn list_tabs(
        &self,
        session: &mut WebViewSession,
    ) -> Result<Vec<crate::tools::webview::WebViewTabState>, String> {
        self.embedded.list_tabs(session)
    }

    fn switch_tab(
        &self,
        session: &mut WebViewSession,
        tab_id: &str,
    ) -> Result<DomSnapshot, String> {
        self.embedded.switch_tab(session, tab_id)
    }

    fn evaluate_js(
        &self,
        session: &mut WebViewSession,
        script: &str,
        policy: &WebSandboxSecurityPolicy,
    ) -> Result<String, String> {
        if let Some(bridge) = self.active_bridge() {
            return crate::tools::webview_native_bridge::native_evaluate_js(
                &bridge, session, script, policy,
            );
        }
        self.embedded.evaluate_js(session, script, policy)
    }

    fn capture_screenshot(&self, session: &mut WebViewSession) -> Result<String, String> {
        if let Some(bridge) = self.active_bridge() {
            return crate::tools::webview_native_bridge::native_capture_screenshot(
                &bridge, session,
            );
        }
        self.embedded.capture_screenshot(session)
    }
}

/// Registry and factory for selecting a [`WebSandboxBackend`] from [`WebSandboxConfig`]
/// (`docs/design/web_sandbox_and_browser.md` §6.2).
#[derive(Debug, Clone, Default)]
pub struct WebSandboxBackendRegistry;

impl WebSandboxBackendRegistry {
    /// Selects the platform default [`WebSandboxBackend`] using [`WebSandboxConfig::default`].
    #[must_use]
    pub fn select_default() -> Arc<dyn WebSandboxBackend> {
        Self::select_with_config(&WebSandboxConfig::default())
    }

    /// Selects a [`WebSandboxBackend`] honoring `config.backend_mode`, `playwright_executable_path`,
    /// `cdp_endpoint`, `allow_custom_host_apis`, and `custom_init_scripts`.
    #[must_use]
    pub fn select_with_config(config: &WebSandboxConfig) -> Arc<dyn WebSandboxBackend> {
        Self::select_with_config_and_hooks(config, WebSandboxJsHookRegistry::shared())
    }

    /// Selects a [`WebSandboxBackend`] with an explicit [`WebSandboxJsHookRegistry`].
    #[must_use]
    pub fn select_with_config_and_hooks(
        config: &WebSandboxConfig,
        js_hooks: WebSandboxJsHookRegistry,
    ) -> Arc<dyn WebSandboxBackend> {
        match config.backend_mode {
            WebSandboxBackendPreference::EmbeddedDomEngine => {
                Arc::new(EmbeddedDomSandboxBackend::from_config(config).with_js_hooks(js_hooks))
            }
            WebSandboxBackendPreference::PlaywrightHeadless => {
                Arc::new(PlaywrightBrowserBackend::from_config(config).with_js_hooks(js_hooks))
            }
            WebSandboxBackendPreference::NativePlatformWebView => {
                Arc::new(PlatformBridgeSandboxBackend::new(
                    WebSandboxBackendKind::NativePlatformWebView,
                    EmbeddedDomSandboxBackend::from_config(config).with_js_hooks(js_hooks),
                ))
            }
            WebSandboxBackendPreference::WebIframeSrcDoc => {
                Arc::new(PlatformBridgeSandboxBackend::new(
                    WebSandboxBackendKind::WebIframeSrcDoc,
                    EmbeddedDomSandboxBackend::from_config(config).with_js_hooks(js_hooks),
                ))
            }
            WebSandboxBackendPreference::Auto => {
                if cfg!(target_arch = "wasm32") {
                    Arc::new(PlatformBridgeSandboxBackend::new(
                        WebSandboxBackendKind::WebIframeSrcDoc,
                        EmbeddedDomSandboxBackend::from_config(config).with_js_hooks(js_hooks),
                    ))
                } else if cfg!(any(target_os = "android", target_os = "ios"))
                    || crate::tools::webview_native_bridge::has_native_webview_bridge()
                {
                    Arc::new(PlatformBridgeSandboxBackend::new(
                        WebSandboxBackendKind::NativePlatformWebView,
                        EmbeddedDomSandboxBackend::from_config(config).with_js_hooks(js_hooks),
                    ))
                } else {
                    let pw = PlaywrightBrowserBackend::from_config(config)
                        .with_js_hooks(js_hooks.clone());
                    if pw.has_native_browser() {
                        Arc::new(pw)
                    } else {
                        Arc::new(
                            EmbeddedDomSandboxBackend::from_config(config).with_js_hooks(js_hooks),
                        )
                    }
                }
            }
        }
    }
}
