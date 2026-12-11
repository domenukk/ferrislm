# Unified Cross-Platform Web Sandbox (`WebSandboxBackend`) & Interactive Browser Architecture (`Track L124`)

This document specifies the normative architecture for `ferrisLM`'s cross-platform **Web Sandbox** (`WebSandboxBackend`) across the Rust agent engine (`crates/flm-agent`), CLI (`crates/flm-cli`), conversation core (`crates/flm-chat`), FFI bridge (`crates/flm-ffi`), and Flutter application (`app`).

It ensures that:

1. **Locally developed web applications and multi-page sites** (`index.html`, `about.html`, `style.css`, `app.js`, SVG/Canvas) always render, navigate, and execute identically for both the **autonomous agent** (`webview_inspect`) and the **human user** (`InteractiveWebAppView`, `FilePreviewWorkbench`).
2. **Every target platform** uses a real, deterministic browser/WebView runtime with injected `__flm_observer` telemetry and control hooks:
   - **Flutter Web (`wasm32` / `dart.library.js_interop`)**: HTML5 `<iframe sandbox="allow-scripts allow-forms allow-modals allow-popups" srcdoc="...">` (`app/lib/src/features/studio/presentation/webview_iframe_web.dart`) controlled via `window.postMessage` and `package:web`.
   - **Android, iOS, and macOS / Desktop Native (`webview_flutter`)**: Native platform WebView (`WKWebView` on iOS/macOS, `android.webkit.WebView` on Android, WebKitGTK/WebView2 or Playwright mirror on Desktop) bridged via `JavaScriptChannel("flmObserverChannel")` and `WebViewSandboxController` (`app/lib/src/features/studio/presentation/webview_sandbox_bridge.dart`).
   - **CLI (`flm chat` / `flm agent`) & Headless Desktop (`PlaywrightBrowserBackend`)**: Real headless Playwright / Chromium browser session spawned from Rust (`crates/flm-agent/src/tools/webview_backend/mod.rs`) with `Page.addInitScript(OBSERVER_SHIM_JS)` and an ephemeral loopback workspace static server (`127.0.0.1:0`).
3. **Explicit Security & Permission Gating (`WebSandboxSecurityPolicy`)**:
   - Arbitrary JavaScript execution (`WebViewAction::Evaluate`) is gated by `Permission::Exec` (`allow_js_eval` in `WebSandboxSecurityPolicy` / `AgentExecutionPolicyMode`).
   - External URL navigation (`http://` / `https://` outside the workspace loopback origin) is gated by `Permission::Network` (`allow_external_navigation`), while local workspace pages (`WorkspaceBundle` / `127.0.0.1:<workspace_port>` / `"flm-sandbox://..."`) are always accessible so the agent can verify what it built even in offline or workspace-scoped modes.

---

## 1. Platform Backend Matrix (`WebSandboxBackendKind`)

| Target Surface                              | Canonical Backend (`WebSandboxBackendKind`)                                                                                          | Rendering & JS Engine                                                                                                                            | Agent Control & Telemetry Injection                                                                                    | Local Workspace Multi-Page Strategy                                                                                                           |
| :------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| **CLI (`flm chat` / `flm agent`)**          | `PlaywrightHeadless` (`PlaywrightBrowserBackend`)                                                                                    | Headless Chromium via Playwright / CDP (`npx playwright` or Chromium `--headless=new --dump-dom`)                                                | `addInitScript(OBSERVER_SHIM_JS)` + `page.evaluate(...)` + viewport PNG/SVG capture                                    | Ephemeral loopback HTTP server (`LocalWorkspaceWebServer` on `127.0.0.1:0`) serving the active workspace root                                 |
| **Flutter Web (`dart2js` & `dart2wasm`)**   | `WebIframeSrcDoc` (`WebIframeBridgeHandle`)                                                                                          | Browser-native HTML5 `<iframe sandbox="allow-scripts allow-forms allow-modals allow-popups" srcdoc="...">` via `package:web` + `dart:js_interop` | `<script id="flm-observer-shim">` injected into `<head>`; bidirectional `window.postMessage` (`flm_cmd` / `flm_event`) | Workspace asset bundler inlines relative `<link rel="stylesheet" href="...">` and `<script src="...">` and intercepts `<a href="...">` clicks |
| **Android & iOS (`webview_flutter`)**       | `NativePlatformWebView` (`WebViewSandboxBridgeWidget`)                                                                               | OS WebView (`android.webkit.WebView` / `WKWebView`)                                                                                              | `JavaScriptChannel("flmObserverChannel")` + `runJavaScriptReturningResult`                                             | Ephemeral loopback HTTP server (`127.0.0.1:0`) or virtual scheme `"flm-sandbox://project/..."` with workspace asset resolver                  |
| **Desktop (`Linux` / `macOS` / `Windows`)** | `NativePlatformWebView` (macOS `WKWebView`) or `PlaywrightHeadless` + interactive Flutter DOM mirror & 1-click System Browser launch | `WKWebView` / Playwright Chromium + live synchronized DOM snapshot & screenshot stream in Flutter                                                | `WebSandboxBackend` trait bridged to `WebViewSandboxController`                                                        | Ephemeral loopback HTTP server (`127.0.0.1:0`) + workspace file resolver                                                                      |

---

## 2. Rust Trait & Data Model (`crates/flm-agent/src/tools/webview_backend/mod.rs`)

### 2.1 `WebSandboxBackendKind` & `WebSandboxSecurityPolicy`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WebSandboxBackendKind {
    /// Headless Playwright / Chromium browser process with ephemeral loopback server.
    PlaywrightHeadless,
    /// Native OS WebView (`webview_flutter` WKWebView / Android WebView) bridged over FFI.
    NativePlatformWebView,
    /// Browser HTML5 `<iframe srcdoc>` bridged over `window.postMessage` (`wasm32`).
    WebIframeSrcDoc,
    /// Deterministic in-process DOM/JS engine used when external browser processes are disabled.
    EmbeddedDomEngine,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebSandboxSecurityPolicy {
    /// Whether the agent is permitted to run arbitrary JS (`WebViewAction::Evaluate`).
    /// Tied to `Permission::Exec` / `AgentExecutionPolicyMode`.
    pub allow_js_eval: bool,
    /// Whether the agent is permitted to navigate to non-loopback external `http(s)://` origins.
    /// Tied to `Permission::Network`.
    pub allow_external_navigation: bool,
    /// Whether local workspace files (`.html`, `.css`, `.js`, images) may be mounted and navigated.
    /// Always `true` by default so the agent can verify locally developed web pages.
    pub allow_local_workspace: bool,
}
```

### 2.2 `WebSandboxBackend` Trait

Every backend implements the synchronous/asynchronous `WebSandboxBackend` trait in `crates/flm-agent/src/tools/webview_backend/mod.rs`:

- `fn kind(&self) -> WebSandboxBackendKind`: Returns the active backend discriminator.
- `fn load_html(&self, session: &mut WebViewSession, html: &str, base_path: Option<&Path>) -> Result<DomSnapshot, String>`: Mounts an HTML document (resolving relative `<link rel="stylesheet">` and `<script src>` assets against `base_path` or the active workspace root), injects `OBSERVER_SHIM_JS`, executes initialization scripts, and returns the sanitized `DomSnapshot`.
- `fn navigate(&self, session: &mut WebViewSession, target: &str, policy: &WebSandboxSecurityPolicy) -> Result<DomSnapshot, String>`: Navigates to a relative workspace file (`"about.html"`, `"./dashboard/index.html"`), a loopback URL (`"http://127.0.0.1:<port>/..."`), or an external URL (when `policy.allow_external_navigation` is `true`).
- `fn click(&self, session: &mut WebViewSession, selector: Option<&str>, x: Option<f64>, y: Option<f64>) -> Result<DomSnapshot, String>`: Dispatches a click event to the matching element (including `<a href="...">` link traversal across local workspace pages and `<button onclick="...">` handlers) and returns the updated `DomSnapshot`.
- `fn input(&self, session: &mut WebViewSession, selector: &str, value: &str) -> Result<DomSnapshot, String>`: Sets an `<input>` / `<textarea>` value, fires `input` and `change` DOM events, and returns the updated `DomSnapshot`.
- `fn evaluate_js(&self, session: &mut WebViewSession, script: &str, policy: &WebSandboxSecurityPolicy) -> Result<String, String>`: Enforces `policy.allow_js_eval` (failing loudly with `PermissionDenied` when disallowed), executes `script` in the active sandbox backend, captures `console.*` and `RuntimeErrorRecord` telemetry into `session`, and returns the serialized evaluation result.
- `fn capture_screenshot(&self, session: &mut WebViewSession) -> Result<String, String>`: Captures a visual viewport screenshot (`data:image/png;base64,...` from Playwright/Native WebView or `data:image/svg+xml;base64,...` from the DOM serializer) and stores it on `session.last_screenshot_data_url`.

---

## 3. Ephemeral Workspace Web Server (`LocalWorkspaceWebServer`)

When an agent develops a multi-file web application in the workspace (for example `index.html`, `about.html`, `css/styles.css`, and `js/app.js`), opening raw `index.html` without a base origin breaks relative `fetch("./data.json")`, ES modules (`<script type="module" src="./js/app.js">`), and multi-page links (`<a href="about.html">`).

`LocalWorkspaceWebServer` (`crates/flm-agent/src/tools/webview_backend/mod.rs`) solves this across all platforms:

1. Binds an ephemeral loopback listener on `127.0.0.1:0` scoped strictly to the canonicalized workspace directory (rejecting any `..` traversal or symlink escape outside the root).
2. Automatically injects `OBSERVER_SHIM_JS` into every `text/html` response served from the workspace root so `console.log`, `window.onerror`, `unhandledrejection`, layout overflow, and `window.__flm_observer.inspectDom()` work seamlessly across multi-page navigations.
3. Also provides `read_workspace_html(workspace_root, entry_rel_path)` and `inject_observer_shim(raw_html)` so workspace HTML files are loaded cleanly without mutating or string-inlining relative `<link>`/`<script>` tags.

### 3.4 DOM Sanitization & Interactive Element Extraction (`crates/flm-agent/src/tools/webview_dom.rs`)

`webview_dom.rs` strips non-visible/noise tags (`script`, `style`, `iframe`, `object`, `embed`, `template`, `svg`, `noscript`, `canvas`, `head`) and extracts interactive DOM elements (`button`, `input`, `textarea`, `select`, `a`) with deterministic bounding boxes and accessibility labels.

---

## 4. Playwright / Headless Chromium Driver (`PlaywrightBrowserBackend`)

On CLI (`flm chat`, `flm agent`) and headless Desktop environments, `PlaywrightBrowserBackend` (`crates/flm-agent/src/tools/webview_backend/mod.rs`):

1. Probes for a working headless browser runner (`npx playwright`, `playwright`, `google-chrome`, `chromium`, or `chromium-browser`).
2. Starts `LocalWorkspaceWebServer` on `127.0.0.1:0` when a workspace directory is attached, or serves `html_source` from an ephemeral loopback endpoint.
3. Executes an injected automation harness script (or Chromium `--headless=new` DOM/JS pass) that loads the target URL/HTML, injects `OBSERVER_SHIM_JS`, runs queued actions (`click`, `input`, `evaluate_js`), extracts the live `DomSnapshot` (`getBoundingClientRect()`, computed styles, `scrollWidth > innerWidth` overflow checks, `console.*` logs, and uncaught exceptions), and captures a viewport screenshot.
4. When run inside hermetic CI containers without a system Chromium binary, `WebSandboxBackendRegistry::select_default` deterministically reports the active backend capability (`PlaywrightHeadless` when Chromium/Playwright is installed, or `EmbeddedDomEngine` with full multi-page workspace resolution, `<a href>` link traversal, `onclick` handler execution, and JS evaluation).

---

## 5. Flutter UI Surfaces (`InteractiveWebAppView` & `FilePreviewWorkbench`)

1. **Flutter Web (`app/lib/src/features/studio/presentation/webview_iframe_web.dart`)**:
   - Compiled via `if (dart.library.js_interop) 'webview_iframe_web.dart'` using `package:web` + `dart:js_interop` + `dart:ui_web` (`HtmlElementView`), ensuring `<iframe sandbox="allow-scripts allow-forms allow-modals allow-popups" srcdoc="...">` works on **both** `flutter build web` (`dart2js`) and `flutter build web --wasm` (`dart2wasm` + WebGPU).
   - Note on external URLs on Flutter Web: third-party websites that send `X-Frame-Options: DENY` / `SAMEORIGIN` or restrictive `Content-Security-Policy: frame-ancestors` headers cannot be framed directly inside a cross-origin browser `<iframe>`; `WebViewSandboxBridgeWidget` surfaces a 1-click **Open in System Browser** button (`webview_open_external_browser`) while rendering all locally stored workspace web pages (`index.html`, `about.html`, CSS/JS bundles) inside the live sandboxed `<iframe>`.
2. **Workspace File Browser (`app/lib/src/features/project/presentation/file_preview_workbench.dart`)**:
   - Selecting any `.html` or `.htm` file in the **Files** workbench automatically mounts `WebViewSandboxBridgeWidget` (`file_preview_html_webview`) with a `WebView` ↔ `Source` toggle pill (`markdown_preview_toggle`), Back/Forward/Reload history (`webview_nav_back`, `webview_nav_forward`, `webview_nav_reload`), live `flm-sandbox://...` address bar (`webview_address_bar`), and sibling workspace file resolution (`resolvePageHtml`).

---

## 6. User Configuration & Explicit Backend Selection (`WebSandboxConfig`, `Track L136` & `Track L147.A.1`)

To ensure users on Desktop, CLI, Mobile, and Web have deterministic control over which sandbox runtime executes their pages (for example, choosing between a local Playwright/Chromium instance, the OS native WebView, or the zero-dependency in-built `EmbeddedDomEngine`), `ferrisLM` exposes first-class configuration in `[web_sandbox]` (`crates/flm-config/src/schema/web_sandbox.rs`, re-exported by `crates/flm-agent/src/tools/webview_runtime.rs`), CLI flags, and the Flutter Settings UI:

### 6.1 Configuration Schema (`[web_sandbox]` in `crates/flm-config/src/schema/web_sandbox.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WebSandboxBackendPreference {
    /// Automatically select the optimal available backend for the host platform:
    /// - Flutter Web (`wasm32`): `WebIframeSrcDoc`
    /// - Android / iOS: `NativePlatformWebView`
    /// - Desktop / CLI: `PlaywrightHeadless` if configured/discovered, else `NativePlatformWebView` (GUI) or `EmbeddedDomEngine` (headless CLI).
    #[default]
    Auto,
    /// Force local Playwright / Headless Chromium (`PlaywrightBrowserBackend`).
    #[serde(alias = "cdp_chrome")]
    PlaywrightHeadless,
    /// Force native OS WebView (`WKWebView` / Android `WebView` / Desktop WebView).
    #[serde(alias = "native_webview")]
    NativePlatformWebView,
    /// Force HTML5 `<iframe sandbox srcdoc>` (`Flutter Web`).
    WebIframeSrcDoc,
    /// Force the in-built deterministic pure-Rust DOM/JS engine (`EmbeddedDomSandboxBackend`).
    #[serde(alias = "pure_rust_html_dom")]
    EmbeddedDomEngine,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebSandboxConfig {
    /// User-selected backend preference (`auto`, `playwright_headless` / `cdp_chrome`, `native_platform_webview` / `native_webview`, `web_iframe_srcdoc`, `embedded_dom_engine` / `pure_rust_html_dom`).
    pub backend_mode: WebSandboxBackendPreference,
    /// Optional explicit path to a local Chromium, Chrome, or Playwright executable.
    pub playwright_executable_path: Option<String>,
    /// Optional Chrome DevTools Protocol (CDP) WebSocket or HTTP endpoint (`ws://127.0.0.1:9222/...`)
    /// to attach to an existing user-managed browser instance on Desktop.
    pub cdp_endpoint: Option<String>,
    /// Optional persistent browser profile directory (`~/.local/share/flm/browser_profile`).
    pub user_data_dir: Option<String>,
    /// Whether arbitrary agent JavaScript evaluation (`WebViewAction::Evaluate`) is permitted.
    pub allow_js_eval: bool,
    /// Whether navigation to non-loopback external `http(s)://` URLs is permitted.
    pub allow_external_navigation: bool,
    /// Whether custom host JavaScript APIs (`window.flmHost.invoke(...)`) are exposed to sandboxed pages.
    pub allow_custom_host_apis: bool,
    /// Custom JavaScript initialization snippets or hook scripts injected into every sandboxed page load.
    pub custom_init_scripts: Vec<String>,
}
```

### 6.2 `WebSandboxBackendRegistry::select_with_config` & `ToolRegistry` Live Wiring

- `WebSandboxBackendRegistry::select_with_config(config: &WebSandboxConfig)` resolves `config.backend_mode`:
  - `EmbeddedDomEngine` $\to$ immediately constructs `EmbeddedDomSandboxBackend` with registered custom JS hooks, even if Chromium is installed on `PATH`.
  - `PlaywrightHeadless` $\to$ uses `config.playwright_executable_path` or `config.cdp_endpoint` if provided, falling back to `PlaywrightBrowserBackend::discover()`.
  - `NativePlatformWebView` / `WebIframeSrcDoc` $\to$ routes through the platform WebView/iframe bridge controller.
  - `Auto` $\to$ selects the platform-optimal backend while honoring `playwright_executable_path` / `cdp_endpoint`.
- `ToolRegistry` (`crates/flm-agent/src/registry.rs`) constructs and hot-reloads `WebViewInspectTool` directly from `FlmConfig.web_sandbox` so changes in `WebSandboxConfigCard` (`Settings › Tools & Agents`) take effect immediately without restarting `ChatApp`.

---

## 7. Platform-Independent Custom JavaScript Host API Hooks (`WebSandboxJsHookRegistry` & `window.flmHost`)

Applications and agents frequently need to expose custom, domain-specific APIs to sandboxed web apps (such as reading/writing scoped workspace key-value state, querying a local model, triggering a host notification, or exposing custom domain bindings like `window.myPlugin.call(...)`) in a way that works **identically across `PlaywrightHeadless`, `NativePlatformWebView`, `WebIframeSrcDoc`, and `EmbeddedDomEngine`**.

### 7.1 Unified JavaScript Hook Contract (`window.flmHost`)

`OBSERVER_SHIM_JS` (together with `WebSandboxJsHookRegistry::render_injected_Bootstrap_js()`) injects a universal host bridge into every sandboxed document before user scripts run:

1. **`window.flmHost.invoke(apiName, args)`**:
   - Invokes a registered host API (`apiName`, e.g. `"workspace.kv_get"` or `"custom.echo"`) with JSON-serializable `args`.
   - Returns a `Promise<any>` (and in synchronous in-built/shim contexts also populates `window.flmHost.lastResult`) resolved with the structured JSON response from the host handler.
2. **`window.flmHost.registerHook(hookName, jsFunction)` & Declarative JS Wrapper Injection**:
   - Every `WebSandboxJsHookSpec` registered in `WebSandboxJsHookRegistry` specifies:
     - `api_name: String` (canonical namespace/method, e.g. `"notes.save"`),
     - `description: String`,
     - `js_wrapper_script: Option<String>` (optional JS snippet injected on page load, e.g. `window.notesApi = { save: (text) => window.flmHost.invoke("notes.save", { text }) };`),
     - `requires_exec_permission: bool`.

### 7.2 Four-Backend Platform-Independent Transport Binding

The exact same `window.flmHost.invoke(apiName, args)` call is transported across all four backends without any page-side code changes:

| Backend (`WebSandboxBackendKind`)                 | Page $\to$ Host Request Transport                                                                                              | Host $\to$ Page Response Resolution                                                                              |
| :------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- |
| **`EmbeddedDomEngine`** (In-Built Rust)           | `evaluate_script_on_session` intercepts `window.flmHost.invoke("...", ...)` and custom hook aliases directly in Rust           | Synchronous dispatch to `WebSandboxJsHookRegistry::invoke` returning serialized JSON result                      |
| **`PlaywrightHeadless`** (CLI / Desktop)          | `OBSERVER_SHIM_JS` sends `fetch("http://127.0.0.1:<port>/__flm_rpc", { method: "POST", body: JSON.stringify({ api, args }) })` | `LocalWorkspaceWebServer` handles `POST /__flm_rpc`, dispatches to `WebSandboxJsHookRegistry`, returns JSON      |
| **`NativePlatformWebView`** (iOS/Android/Desktop) | `window.flmObserverChannel.postMessage(JSON.stringify({ event_type: "host_rpc_request", rpc_id, api, args }))`                 | `WebViewSandboxController` dispatches to host handler and calls `window.__flm_observer._resolveRpc(rpc_id, res)` |
| **`WebIframeSrcDoc`** (Flutter Web)               | `window.parent.postMessage({ flm_host_rpc: { rpc_id, api, args } }, "*")`                                                      | `WebIframeBridgeHandle` dispatches to host handler and posts `{ flm_host_rpc_result: { rpc_id, result } }`       |
