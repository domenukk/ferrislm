#![forbid(unsafe_code)]
//! Loopback JSON-RPC router and `LocalWorkspaceWebServer` lifecycle.

use super::{
    Arc, AtomicBool, DynamicHttpHandler, Ordering, Path, PathBuf, TcpListener,
    WebSandboxJsHookRegistry, thread,
};
#[cfg(any(target_arch = "wasm32", target_os = "ios"))]
use super::{Duration, handle_workspace_http_connection_with_handler};
#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
use super::{
    HEADER_SEC_FETCH_DEST, HEADER_USER_AGENT, HEADER_X_FLM_OBSERVER_SHIM,
    dynamic_handler::{AxumDynamicDispatch, try_dispatch_axum_dynamic_request},
    eval_flm_rpc_forbidden_json, inject_custom_js_bootstrap, inject_observer_shim,
    is_allowed_loopback_origin, is_loopback_host_header, resolve_and_compile_workspace_http_asset,
    should_inject_observer_shim,
};
#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
use crate::tools::{
    transpile_inline_ts_and_scss_in_html, webview_server_security::is_forbidden_webview_asset_path,
};

#[derive(Debug, Clone, serde::Deserialize)]
struct FlmRpcRequest {
    #[serde(default, alias = "api_name")]
    api: String,
    #[serde(default = "default_loopback_session_id")]
    session_id: String,
    #[serde(default = "default_empty_json_object")]
    args: serde_json::Value,
}

fn default_loopback_session_id() -> String {
    "loopback".to_owned()
}

fn default_empty_json_object() -> serde_json::Value {
    serde_json::Value::Object(serde_json::Map::new())
}

#[derive(Debug, Clone, serde::Serialize)]
struct FlmRpcErrorResponse<'a> {
    ok: bool,
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    api: Option<&'a str>,
    error: String,
}

#[derive(Debug, Clone, serde::Serialize)]
struct FlmRpcSuccessResponse<'a> {
    ok: bool,
    status: &'static str,
    api: &'a str,
    result: serde_json::Value,
    #[serde(flatten)]
    flattened_fields: std::collections::BTreeMap<String, serde_json::Value>,
}

fn serialize_rpc_value<T: serde::Serialize>(val: T) -> serde_json::Value {
    match serde_json::to_value(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "Failed serializing FlmRpc response");
            serde_json::Value::Object(serde_json::Map::new())
        }
    }
}

pub(super) fn eval_flm_rpc_json(
    body_str: &str,
    js_hooks: &WebSandboxJsHookRegistry,
    allow_custom_host_apis: bool,
) -> (u16, serde_json::Value) {
    let req: FlmRpcRequest = match serde_json::from_str(body_str) {
        Ok(req) => req,
        Err(err) => {
            tracing::debug!(error = %err, "Failed to parse RPC JSON payload");
            return (
                400,
                serialize_rpc_value(FlmRpcErrorResponse {
                    ok: false,
                    status: "error",
                    api: None,
                    error: format!("invalid JSON in /__flm_rpc body: {err}"),
                }),
            );
        }
    };
    let api_name = req.api.trim();
    if api_name.is_empty() {
        return (
            400,
            serialize_rpc_value(FlmRpcErrorResponse {
                ok: false,
                status: "error",
                api: None,
                error: "missing 'api' field in /__flm_rpc request".to_owned(),
            }),
        );
    }
    match js_hooks.invoke_with_policy(
        &req.session_id,
        api_name,
        &req.args,
        allow_custom_host_apis,
        true,
    ) {
        Ok(result_val) => {
            let flattened_fields = match &result_val {
                serde_json::Value::Object(map) => {
                    map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
                }
                _ => std::collections::BTreeMap::new(),
            };
            (
                200,
                serialize_rpc_value(FlmRpcSuccessResponse {
                    ok: true,
                    status: "ok",
                    api: api_name,
                    result: result_val,
                    flattened_fields,
                }),
            )
        }
        Err(err) => {
            let code = if err.contains("PermissionDenied") {
                403
            } else {
                400
            };
            (
                code,
                serialize_rpc_value(FlmRpcErrorResponse {
                    ok: false,
                    status: "error",
                    api: Some(api_name),
                    error: err,
                }),
            )
        }
    }
}

#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
#[derive(Clone)]
struct AxumWorkspaceState {
    root: PathBuf,
    js_hooks: WebSandboxJsHookRegistry,
    allow_custom_host_apis: bool,
    web_modules_router: axum::Router,
    dynamic_handler: Option<Arc<dyn DynamicHttpHandler>>,
}

#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
async fn handle_axum_rpc(
    axum::extract::State(state): axum::extract::State<AxumWorkspaceState>,
    headers: axum::http::HeaderMap,
    body: String,
) -> impl axum::response::IntoResponse {
    use axum::http::{HeaderValue, StatusCode, header};
    let strict_ascii_hdr = |name: &str| -> Result<Option<&str>, ()> {
        let Some(val) = headers.get(name) else {
            return Ok(None);
        };
        match val.to_str() {
            Ok(s) if s.is_ascii() => Ok(Some(s)),
            Ok(_) => Err(()),
            Err(err) => {
                tracing::debug!(error = %err, header = %name, "non-ASCII HTTP header in /__flm_rpc rejected");
                Err(())
            }
        }
    };
    let ct_opt = match headers.get(header::CONTENT_TYPE) {
        Some(v) => match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "non-ASCII Content-Type in /__flm_rpc");
                None
            }
        },
        None => None,
    };
    let hdrs = crate::tools::webview_server_security::RpcCsrfHeaderSet {
        host: strict_ascii_hdr("host"),
        origin: strict_ascii_hdr("origin"),
        sec_fetch_site: strict_ascii_hdr("sec-fetch-site"),
        csrf_token: strict_ascii_hdr(crate::tools::webview_server_security::HEADER_FLM_CSRF_TOKEN),
        content_type: ct_opt,
    };
    let allowed = crate::tools::webview_server_security::verify_rpc_csrf_headers(
        &hdrs,
        state.js_hooks.csrf_token(),
        is_loopback_host_header,
        is_allowed_loopback_origin,
    );
    let (code, resp_json) = if allowed {
        eval_flm_rpc_json(body.trim(), &state.js_hooks, state.allow_custom_host_apis)
    } else {
        (
            403_u16,
            eval_flm_rpc_forbidden_json(
                "cross-origin, missing CSRF token, or invalid Host/Content-Type request to /__flm_rpc blocked",
            ),
        )
    };
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST);
    (
        status,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json; charset=utf-8"),
        )],
        resp_json.to_string(),
    )
}

#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
fn build_axum_asset_response(
    content_type: &'static str,
    bytes: Vec<u8>,
) -> axum::response::Response {
    use axum::{
        body::Body,
        http::{HeaderValue, StatusCode, header},
        response::Response,
    };
    let mut resp = Response::new(Body::from(bytes));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
fn axum_header_str<'a>(headers: &'a axum::http::HeaderMap, name: &str) -> Option<&'a str> {
    let val = headers.get(name)?;
    match val.to_str() {
        Ok(s) => Some(s),
        Err(err) => {
            tracing::trace!(header = name, error = %err, "non-ASCII header value in webview server");
            None
        }
    }
}

#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
async fn handle_axum_asset(
    axum::extract::State(state): axum::extract::State<AxumWorkspaceState>,
    mut req: axum::http::Request<axum::body::Body>,
) -> axum::response::Response {
    use axum::{
        body::to_bytes,
        http::{HeaderValue, StatusCode, header},
        response::IntoResponse,
    };
    use tower::ServiceExt as _;
    let inject_shim = should_inject_observer_shim(
        axum_header_str(req.headers(), HEADER_USER_AGENT),
        axum_header_str(req.headers(), HEADER_SEC_FETCH_DEST),
        axum_header_str(req.headers(), HEADER_X_FLM_OBSERVER_SHIM),
    );
    if let Some(ref handler) = state.dynamic_handler {
        match try_dispatch_axum_dynamic_request(
            Arc::clone(handler),
            req,
            Some(&state.root),
            &state.js_hooks,
            inject_shim,
        )
        .await
        {
            AxumDynamicDispatch::Handled(dynamic_resp) => return dynamic_resp,
            AxumDynamicDispatch::FallThrough(reconstructed_req) => req = *reconstructed_req,
        }
    }
    let req_path = req.uri().path().to_owned();
    let Ok(rel_owned) =
        crate::tools::webview_server_security::percent_decode_and_sanitize_req_path(&req_path)
    else {
        return (
            StatusCode::FORBIDDEN,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            )],
            "403 Forbidden".to_owned(),
        )
            .into_response();
    };
    let rel = rel_owned.as_str();
    if is_forbidden_webview_asset_path(&state.root, rel) {
        return (
            StatusCode::FORBIDDEN,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            )],
            "403 Forbidden".to_owned(),
        )
            .into_response();
    }
    match axum::http::Uri::try_from(format!("/{rel}")) {
        Ok(sanitized_uri) => *req.uri_mut() = sanitized_uri,
        Err(err) => {
            tracing::debug!(error = %err, rel = %rel, "failed constructing sanitized webview URI");
        }
    }
    let is_html = Path::new(rel)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("html") || e.eq_ignore_ascii_case("htm"));

    if !is_html || inject_shim {
        match state.web_modules_router.clone().oneshot(req).await {
            Ok(dev_resp) if dev_resp.status() != StatusCode::NOT_FOUND => {
                if is_html && dev_resp.status() == StatusCode::OK {
                    match to_bytes(dev_resp.into_body(), 16 * 1024 * 1024).await {
                        Ok(raw_bytes) => {
                            let raw_html = String::from_utf8_lossy(&raw_bytes);
                            let transpiled =
                                transpile_inline_ts_and_scss_in_html(&raw_html, Some(&state.root));
                            let with_shim = inject_observer_shim(&transpiled);
                            let body = inject_custom_js_bootstrap(
                                &with_shim,
                                &state.js_hooks.render_bootstrap_js(),
                                &[],
                            )
                            .into_bytes();
                            return build_axum_asset_response("text/html; charset=utf-8", body);
                        }
                        Err(err) => {
                            tracing::debug!(error = %err, "failed reading HTML body from web_modules::Dev");
                        }
                    }
                } else {
                    return dev_resp.into_response();
                }
            }
            Ok(_not_found) => {}
            Err(infallible) => match infallible {},
        }
    }

    match resolve_and_compile_workspace_http_asset(&state.root, rel, &state.js_hooks, inject_shim) {
        Ok((content_type, bytes)) => build_axum_asset_response(content_type, bytes),
        Err(err) => (
            StatusCode::NOT_FOUND,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            )],
            format!("404 Not Found: {err}"),
        )
            .into_response(),
    }
}

/// Builds an [`axum::Router`] backed by `web_modules::Dev`.
///
/// Includes live TypeScript/SCSS compilation, mtime caching, `tower-livereload`, `POST /__flm_rpc`
/// custom host API dispatch, and inline `<script lang="ts">` / `<style lang="scss">` transformation.
#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
pub fn build_workspace_axum_router(
    workspace_root: PathBuf,
    js_hooks: WebSandboxJsHookRegistry,
    allow_custom_host_apis: bool,
) -> axum::Router {
    build_workspace_axum_router_with_handler(workspace_root, js_hooks, allow_custom_host_apis, None)
}

/// Builds an [`axum::Router`] backed by `web_modules::Dev` and an optional [`DynamicHttpHandler`].
///
/// Dispatches dynamic HTTP verbs before falling through to static workspace asset serving.
#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
pub fn build_workspace_axum_router_with_handler(
    workspace_root: PathBuf,
    js_hooks: WebSandboxJsHookRegistry,
    allow_custom_host_apis: bool,
    dynamic_handler: Option<Arc<dyn DynamicHttpHandler>>,
) -> axum::Router {
    let web_modules_router = web_modules::Dev::new()
        .root(&workspace_root)
        .skip_duplicates(true)
        .router();

    let state = AxumWorkspaceState {
        root: workspace_root,
        js_hooks,
        allow_custom_host_apis,
        web_modules_router,
        dynamic_handler,
    };

    axum::Router::new()
        .route("/__flm_rpc", axum::routing::post(handle_axum_rpc))
        .fallback(handle_axum_asset)
        .with_state(state)
}

/// Loopback HTTP server (`127.0.0.1:<port>`) serving local workspace files.
///
/// Supports live TypeScript and SCSS compilation (`axum` + `web_modules::Dev` on Desktop/Android),
/// optional dynamic Python HTTP route handlers ([`DynamicHttpHandler`]),
/// and `POST /__flm_rpc` custom host APIs (`docs/design/web_sandbox_and_browser.md` §3, §7.2).
#[derive(Debug)]
pub struct LocalWorkspaceWebServer {
    workspace_root: PathBuf,
    port: u16,
    js_hooks: WebSandboxJsHookRegistry,
    has_dynamic_handler: bool,
    shutdown: Arc<AtomicBool>,
    #[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl LocalWorkspaceWebServer {
    /// Starts an ephemeral loopback server bound to `127.0.0.1:0` serving `workspace_root`
    /// with the shared [`WebSandboxJsHookRegistry`].
    ///
    /// # Errors
    ///
    /// Returns an error if the loopback TCP listener cannot be bound or configured.
    pub fn start(workspace_root: impl Into<PathBuf>) -> Result<Self, String> {
        Self::start_with_hooks(workspace_root, WebSandboxJsHookRegistry::shared(), true)
    }

    /// Starts an ephemeral loopback server with an explicit [`WebSandboxJsHookRegistry`] and
    /// `allow_custom_host_apis` policy flag.
    ///
    /// # Errors
    ///
    /// Returns an error if the loopback TCP listener cannot be bound or configured.
    pub fn start_with_hooks(
        workspace_root: impl Into<PathBuf>,
        js_hooks: WebSandboxJsHookRegistry,
        allow_custom_host_apis: bool,
    ) -> Result<Self, String> {
        Self::start_with_hooks_on_port(workspace_root, js_hooks, allow_custom_host_apis, None)
    }

    /// Starts a loopback server on `127.0.0.1:{requested_port}` (`None` for OS-assigned ephemeral port)
    /// powered by `axum` and `web_modules::Dev` on Desktop and Android.
    ///
    /// # Errors
    ///
    /// Returns an error if the loopback TCP listener cannot be bound or configured.
    pub fn start_with_hooks_on_port(
        workspace_root: impl Into<PathBuf>,
        js_hooks: WebSandboxJsHookRegistry,
        allow_custom_host_apis: bool,
        requested_port: Option<u16>,
    ) -> Result<Self, String> {
        Self::start_with_hooks_and_handler_on_port(
            workspace_root,
            js_hooks,
            allow_custom_host_apis,
            requested_port,
            None,
        )
    }

    /// Starts a loopback server on `127.0.0.1:{requested_port}` with an optional [`DynamicHttpHandler`].
    ///
    /// Dispatches `GET`/`POST`/`PUT`/`DELETE`/`PATCH` routes dynamically before static asset fallthrough.
    ///
    /// # Errors
    ///
    /// Returns an error if the loopback TCP listener cannot be bound or configured.
    pub fn start_with_hooks_and_handler_on_port(
        workspace_root: impl Into<PathBuf>,
        js_hooks: WebSandboxJsHookRegistry,
        allow_custom_host_apis: bool,
        requested_port: Option<u16>,
        dynamic_handler: Option<Arc<dyn DynamicHttpHandler>>,
    ) -> Result<Self, String> {
        const EPHEMERAL_LOOPBACK_ADDR: &str = "127.0.0.1:0";
        let has_dynamic_handler = dynamic_handler.is_some();
        let root = workspace_root.into();
        let bind_addr = match requested_port {
            Some(port) => format!("127.0.0.1:{port}"),
            None => EPHEMERAL_LOOPBACK_ADDR.to_owned(),
        };
        let std_listener = match TcpListener::bind(&bind_addr) {
            Ok(listener) => listener,
            Err(err)
                if err.kind() == std::io::ErrorKind::AddrInUse
                    && requested_port.is_some_and(|p| p != 0) =>
            {
                let fallback = TcpListener::bind(EPHEMERAL_LOOPBACK_ADDR).map_err(|fb_err| {
                    format!(
                        "failed to bind LocalWorkspaceWebServer on {bind_addr} ({err}) and fallback {EPHEMERAL_LOOPBACK_ADDR}: {fb_err}"
                    )
                })?;
                tracing::info!(
                    requested_addr = %bind_addr,
                    "requested workspace server port in use; bound ephemeral loopback port"
                );
                fallback
            }
            Err(err) => {
                return Err(format!(
                    "failed to bind LocalWorkspaceWebServer on {bind_addr}: {err}"
                ));
            }
        };
        let port = std_listener
            .local_addr()
            .map_err(|e| format!("failed to query local_addr: {e}"))?
            .port();
        std_listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to set nonblocking listener: {e}"))?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let root_clone = root.clone();
        let hooks_clone = js_hooks.clone();

        #[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
        {
            let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
            let worker = thread::spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(err) => {
                        tracing::error!(error = %err, "failed building tokio runtime for Axum workspace server");
                        return;
                    }
                };
                rt.block_on(async move {
                    let listener = match tokio::net::TcpListener::from_std(std_listener) {
                        Ok(l) => l,
                        Err(err) => {
                            tracing::error!(error = %err, "failed converting std TcpListener to tokio TcpListener");
                            return;
                        }
                    };
                    let app = build_workspace_axum_router_with_handler(
                        root_clone,
                        hooks_clone,
                        allow_custom_host_apis,
                        dynamic_handler,
                    );
                    if let Err(err) = axum::serve(listener, app)
                        .with_graceful_shutdown(async move {
                            if let Err(err) = shutdown_rx.await {
                                tracing::trace!(error = %err, "Axum workspace server shutdown sender dropped");
                            }
                        })
                        .await
                    {
                        tracing::debug!(error = %err, "Axum workspace web server exited");
                    }
                });
            });

            Ok(Self {
                workspace_root: root,
                port,
                js_hooks,
                has_dynamic_handler,
                shutdown,
                shutdown_tx: Some(shutdown_tx),
                worker: Some(worker),
            })
        }

        #[cfg(any(target_arch = "wasm32", target_os = "ios"))]
        {
            const WEBVIEW_LOOPBACK_READ_TIMEOUT: Duration = Duration::from_millis(250);
            const WEBVIEW_LOOPBACK_ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(5);
            let shutdown_flag = Arc::clone(&shutdown);
            let worker = thread::spawn(move || {
                while !shutdown_flag.load(Ordering::Relaxed) {
                    match std_listener.accept() {
                        Ok((mut stream, _addr)) => {
                            if let Err(err) = stream.set_nonblocking(false) {
                                tracing::debug!(error = %err, "failed to set blocking mode on loopback webview stream");
                            }
                            if let Err(err) =
                                stream.set_read_timeout(Some(WEBVIEW_LOOPBACK_READ_TIMEOUT))
                            {
                                tracing::debug!(error = %err, "failed to set read timeout on loopback webview stream");
                            }
                            handle_workspace_http_connection_with_handler(
                                &mut stream,
                                &root_clone,
                                &hooks_clone,
                                allow_custom_host_apis,
                                dynamic_handler.as_deref(),
                            );
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(WEBVIEW_LOOPBACK_ACCEPT_POLL_INTERVAL);
                        }
                        Err(err) => {
                            tracing::debug!(error = %err, "loopback webview listener accept ended");
                            break;
                        }
                    }
                }
            });

            Ok(Self {
                workspace_root: root,
                port,
                js_hooks,
                has_dynamic_handler,
                shutdown,
                worker: Some(worker),
            })
        }
    }

    /// Returns `true` if this server has a dynamic HTTP request handler attached.
    #[must_use]
    pub const fn has_dynamic_handler(&self) -> bool {
        self.has_dynamic_handler
    }

    /// Returns the HTTP engine identifier (`"axum+web_modules"` on Desktop/Android).
    #[must_use]
    pub const fn engine_name(&self) -> &'static str {
        #[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
        {
            "axum+web_modules"
        }
        #[cfg(any(target_arch = "wasm32", target_os = "ios"))]
        {
            "loopback_tcp"
        }
    }

    /// Returns the workspace root served by this loopback server.
    #[must_use]
    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    /// Returns the attached [`WebSandboxJsHookRegistry`].
    #[must_use]
    pub const fn js_hooks(&self) -> &WebSandboxJsHookRegistry {
        &self.js_hooks
    }

    /// Returns the ephemeral TCP port bound on `127.0.0.1`.
    #[must_use]
    pub const fn port(&self) -> u16 {
        self.port
    }

    /// Returns the base URL (`http://127.0.0.1:<port>`).
    #[must_use]
    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// Returns the loopback URL for a workspace-relative path (`http://127.0.0.1:<port>/<rel_path>`).
    #[must_use]
    pub fn url_for(&self, rel_path: &str) -> String {
        let clean = rel_path.trim_start_matches('/');
        format!("http://127.0.0.1:{}/{clean}", self.port)
    }
}

impl Drop for LocalWorkspaceWebServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        #[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
        if let Some(tx) = self.shutdown_tx.take()
            && tx.send(()) == Err(())
        {
            tracing::trace!("Axum workspace server shutdown receiver already dropped");
        }
        if let Some(handle) = self.worker.take()
            && let Err(err) = handle.join()
        {
            tracing::debug!(?err, "loopback webview worker thread panicked on join");
        }
    }
}

pub(crate) use crate::tools::webview_dom::*;
