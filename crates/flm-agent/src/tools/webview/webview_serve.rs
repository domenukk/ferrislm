#![forbid(unsafe_code)]
//! `serve` and `stop_server` handlers extracted from `webview_tail.rs` with directory and execution-mode hardening (`SEC-12`).

use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use crate::{permission::Permission, tools::webview_output::WebViewServeOutput};
use crate::{
    tool::{Tool, ToolError},
    tools::{
        webview::{WebViewArgs, WebViewInspectTool},
        webview_output::{WebViewActionPayload, WebViewStopServerOutput},
    },
};

#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_SERVE_ENTRY: &str = "index.html";

#[cfg(not(target_arch = "wasm32"))]
fn is_forbidden_serve_entry_path(rel_path: &str) -> bool {
    if crate::tools::fs::is_ferrislm_path(rel_path) {
        return true;
    }
    for comp in std::path::Path::new(rel_path).components() {
        match comp {
            std::path::Component::ParentDir => return true,
            std::path::Component::Normal(seg) => {
                if let Some(s) = seg.to_str() {
                    let lower = s.to_ascii_lowercase();
                    if matches!(
                        lower.as_str(),
                        ".git"
                            | ".jj"
                            | ".flm"
                            | ".ferrislm"
                            | ".claude"
                            | ".opencode"
                            | "opencode.json"
                            | ".ssh"
                            | ".aws"
                            | ".gnupg"
                            | "secrets.toml"
                    ) || lower == ".env"
                        || lower.starts_with(".env.")
                    {
                        return true;
                    }
                }
            }
            std::path::Component::CurDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => {}
        }
    }
    false
}

impl WebViewInspectTool {
    pub(super) fn execute_serve(
        &self,
        session_id: &str,
        parsed: &WebViewArgs,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> Result<WebViewActionPayload, ToolError> {
        #[cfg(target_arch = "wasm32")]
        {
            tracing::debug!(
                session_id,
                backend_refs = Arc::strong_count(active_backend),
                port = ?parsed.port,
                "webview serve rejected on wasm32"
            );
            Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: "background HTTP server (`serve`) is not supported on wasm32; use `write_html` or `navigate` to render inside the embedded WebView sandbox".to_owned(),
            })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if session_id.trim().is_empty()
                || session_id.contains("..")
                || session_id
                    .chars()
                    .any(|c| c.is_control() || matches!(c, '/' | '\\' | ':'))
            {
                return Err(ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid webview session_id '{session_id}'"),
                });
            }
            let serve_root = if let Some(ref root) = self.workspace_root {
                root.clone()
            } else {
                let fallback_dir =
                    std::env::temp_dir().join(format!("flm_webview_serve_{session_id}"));
                std::fs::create_dir_all(&fallback_dir).map_err(|err| {
                    ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!(
                            "failed creating serve root {}: {err}",
                            fallback_dir.display()
                        ),
                    }
                })?;
                fallback_dir
            };

            if serve_root.components().any(|comp| {
                matches!(
                    comp,
                    std::path::Component::Normal(seg)
                        if seg.to_str().is_some_and(is_forbidden_serve_entry_path)
                )
            }) {
                return Err(ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::WriteLocal,
                    reason: format!(
                        "webview serve root '{}' cannot be inside a protected or hidden VCS/config directory",
                        serve_root.display()
                    ),
                });
            }

            let entry_rel = parsed
                .url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .and_then(|raw| {
                    if let Some(after_scheme) = raw
                        .strip_prefix("http://")
                        .or_else(|| raw.strip_prefix("https://"))
                    {
                        let path_part = after_scheme
                            .split_once('/')
                            .map_or("", |(_auth, rest)| rest)
                            .split(['?', '#'])
                            .next()
                            .unwrap_or("")
                            .trim_start_matches('/');
                        (!path_part.is_empty()).then_some(path_part)
                    } else {
                        let cleaned = raw.trim_start_matches('/');
                        (!cleaned.is_empty()).then_some(cleaned)
                    }
                })
                .unwrap_or(DEFAULT_SERVE_ENTRY);

            if is_forbidden_serve_entry_path(entry_rel) {
                return Err(ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::WriteLocal,
                    reason: format!(
                        "webview serve cannot target protected or hidden VCS/config path '{entry_rel}'"
                    ),
                });
            }

            if let Some(html_payload) = parsed.html.as_deref() {
                if matches!(
                    self.execution_mode,
                    flm_config::SessionExecutionMode::PlanReadOnly
                        | flm_config::SessionExecutionMode::Anonymous
                ) {
                    return Err(ToolError::PermissionDenied {
                        name: self.name().clone(),
                        permission: Permission::WriteLocal,
                        reason: format!(
                            "webview serve cannot write HTML files to disk in {} mode",
                            self.execution_mode
                        ),
                    });
                }
                let target_file = crate::tools::webview_backend::resolve_contained_workspace_path(
                    &serve_root,
                    "",
                    entry_rel,
                )
                .map_err(|reason| ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::WriteLocal,
                    reason,
                })?;
                if crate::tools::webview_server_security::is_forbidden_resolved_candidate(
                    &serve_root,
                    &target_file,
                ) {
                    return Err(ToolError::PermissionDenied {
                        name: self.name().clone(),
                        permission: Permission::WriteLocal,
                        reason: "webview serve cannot write protected, hidden, or symlinked files"
                            .to_owned(),
                    });
                }
                if let Some(parent) = target_file.parent() {
                    std::fs::create_dir_all(parent).map_err(|err| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("failed creating parent dir {}: {err}", parent.display()),
                    })?;
                }
                std::fs::write(&target_file, html_payload).map_err(|err| {
                    ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("failed writing {}: {err}", target_file.display()),
                    }
                })?;
                let (backend, hooks, allow_custom, root_clone) = (
                    Arc::clone(active_backend),
                    self.js_hooks.clone(),
                    self.sandbox_config.allow_custom_host_apis,
                    serve_root.clone(),
                );
                self.registry.update_session(session_id, |sess| {
                    sess.js_hooks = Some(hooks);
                    sess.allow_custom_host_apis = allow_custom;
                    if let Err(err) = backend.load_html(
                        sess,
                        html_payload,
                        Some(root_clone.as_path()),
                        Some(entry_rel),
                    ) {
                        tracing::debug!(error = %err, "webview backend load_html during serve returned error");
                    }
                });
            }

            let server = self
                .registry
                .start_session_server(
                    session_id,
                    serve_root.clone(),
                    self.js_hooks.clone(),
                    self.sandbox_config.allow_custom_host_apis,
                    parsed.port,
                )
                .map_err(|message| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message,
                })?;
            let url = server.url_for(entry_rel);
            Ok(WebViewActionPayload::Serve(WebViewServeOutput {
                session_id: session_id.to_owned(),
                action: "serve".to_owned(),
                status: "serving".to_owned(),
                engine: server.engine_name().to_owned(),
                port: server.port(),
                base_url: server.base_url(),
                url,
                workspace_root: serve_root.to_string_lossy().into_owned(),
                live_reload: true,
                typescript_and_scss: true,
            }))
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::unused_self,
            reason = "browsers have no workspace server registry to stop"
        )
    )]
    pub(super) fn execute_stop_server(&self, session_id: &str) -> WebViewActionPayload {
        #[cfg(target_arch = "wasm32")]
        let was_running = false;
        #[cfg(not(target_arch = "wasm32"))]
        let was_running = self.registry.stop_session_server(session_id);
        WebViewActionPayload::StopServer(WebViewStopServerOutput {
            session_id: session_id.to_owned(),
            action: "stop_server".to_owned(),
            status: "stopped".to_owned(),
            was_running,
        })
    }
}

impl super::WebViewSessionRegistry {
    /// Explicitly permits navigation and loopback fetch to a workspace dev server bound to `port`.
    ///
    /// Returns `true` when `port > 0` and the port was newly registered.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn register_loopback_port(&self, port: u16) -> bool {
        if port == 0 {
            return false;
        }
        match self.registered_loopback_ports.write() {
            Ok(mut set) => set.insert(port),
            Err(err) => {
                tracing::error!(
                    "failed write lock on WebViewSessionRegistry registered_loopback_ports: {err}"
                );
                false
            }
        }
    }

    /// Removes an explicitly registered loopback dev-server `port`.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn unregister_loopback_port(&self, port: u16) -> bool {
        match self.registered_loopback_ports.write() {
            Ok(mut set) => set.remove(&port),
            Err(err) => {
                tracing::error!(
                    "failed write lock on WebViewSessionRegistry registered_loopback_ports: {err}"
                );
                false
            }
        }
    }

    /// Validates a strict loopback authority (`"127.0.0.1:<port>"`, `"localhost:<port>"`,
    /// `"[::1]:<port>"`, or `"http://127.0.0.1:<port>/..."`) and registers its port.
    ///
    /// Rejects non-loopback hosts, malformed authorities, and port `0`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn allow_loopback_authority(&self, authority_or_url: &str) -> bool {
        let trimmed = authority_or_url.trim();
        let candidate_url = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            std::borrow::Cow::Borrowed(trimmed)
        } else {
            std::borrow::Cow::Owned(format!("http://{trimmed}/"))
        };
        match crate::tools::webview_server_security::classify_strict_loopback_http_url(
            candidate_url.as_ref(),
        ) {
            Ok(crate::tools::webview_server_security::LoopbackUrlClassification::Loopback(
                parsed,
            )) => self.register_loopback_port(parsed.port),
            Ok(
                crate::tools::webview_server_security::LoopbackUrlClassification::External
                | crate::tools::webview_server_security::LoopbackUrlClassification::NotHttp,
            ) => false,
            Err(err) => {
                tracing::debug!(error = %err, authority = %trimmed, "rejected non-loopback authority in allow_loopback_authority");
                false
            }
        }
    }

    /// Associates a loopback `port` discovered from a live `shell(daemon: true)` process with `daemon_id`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn register_daemon_loopback_port(&self, daemon_id: crate::task::TaskId, port: u16) {
        if port == 0 {
            return;
        }
        match self.daemon_loopback_ports.write() {
            Ok(mut map) => {
                map.insert(port, daemon_id);
            }
            Err(err) => {
                tracing::error!(
                    "failed write lock on WebViewSessionRegistry daemon_loopback_ports: {err}"
                );
            }
        }
    }

    /// Removes all daemon-owned loopback ports associated with `daemon_id`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn unregister_daemon_loopback_ports(&self, daemon_id: &crate::task::TaskId) {
        match self.daemon_loopback_ports.write() {
            Ok(mut map) => {
                map.retain(|_, owner| owner != daemon_id);
            }
            Err(err) => {
                tracing::error!(
                    "failed write lock on WebViewSessionRegistry daemon_loopback_ports: {err}"
                );
            }
        }
    }

    /// Returns `true` if `authority` (`"127.0.0.1:<port>"`) matches an active workspace HTTP server
    /// or a live workspace daemon dev server.
    ///
    /// Browsers cannot host a workspace HTTP server, so there it is always `false`.
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub const fn has_active_server_on_authority(&self, _authority: &str) -> bool {
        false
    }

    /// Returns `true` if `authority` (`"127.0.0.1:<port>"`) matches an active workspace HTTP server,
    /// an explicitly registered loopback dev-server port, or a live `shell(daemon: true)` server.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn has_active_server_on_authority(&self, authority: &str) -> bool {
        let Some(port_str) = authority.strip_prefix(super::LOOPBACK_AUTHORITY_PREFIX) else {
            return false;
        };
        let port = match port_str.parse::<u16>() {
            Ok(p) if p > 0 => p,
            Ok(_) => return false,
            Err(err) => {
                tracing::debug!(error = %err, port_str, "authority port parse failed");
                return false;
            }
        };
        let has_static_server = match self.servers.read() {
            Ok(map) => map.values().any(|srv| srv.port() == port),
            Err(err) => {
                tracing::error!("failed read lock on WebViewSessionRegistry servers: {err}");
                false
            }
        };
        if has_static_server {
            return true;
        }
        let has_explicit_port = match self.registered_loopback_ports.read() {
            Ok(set) => set.contains(&port),
            Err(err) => {
                tracing::error!(
                    "failed read lock on WebViewSessionRegistry registered_loopback_ports: {err}"
                );
                false
            }
        };
        if has_explicit_port {
            return true;
        }
        #[cfg(feature = "tool-shell")]
        {
            let active_daemon_port = match self.daemon_loopback_ports.read() {
                Ok(map) => map
                    .get(&port)
                    .is_some_and(crate::tools::ShellTool::is_detached_daemon_active),
                Err(err) => {
                    tracing::error!(
                        "failed read lock on WebViewSessionRegistry daemon_loopback_ports: {err}"
                    );
                    false
                }
            };
            if active_daemon_port {
                return true;
            }
            if crate::tools::ShellTool::has_active_daemon_listening_on_loopback_port(port) {
                return true;
            }
        }
        false
    }
}

impl super::WebViewSession {
    /// Aggregates bounded `console.error`, `window.onerror`, and unhandled rejection messages.
    #[must_use]
    pub fn collected_console_errors(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut push_bounded = |msg: String| {
            if !msg.is_empty()
                && out.len() < super::MAX_SNAPSHOT_TELEMETRY_ERRORS
                && !out.contains(&msg)
            {
                out.push(msg);
            }
        };
        for log in &self.console_logs {
            if log.level.eq_ignore_ascii_case("error") {
                push_bounded(log.message.clone());
            }
        }
        for err in &self.runtime_errors {
            push_bounded(err.message.clone());
        }
        for rej in &self.unhandled_rejections {
            push_bounded(format!("UnhandledRejection: {}", rej.message));
        }
        if let Some(ref snap) = self.dom_snapshot {
            for msg in &snap.console_errors {
                push_bounded(msg.clone());
            }
        }
        out
    }

    /// Aggregates bounded non-2xx HTTP `fetch` responses and rejected network calls.
    #[must_use]
    pub fn collected_network_errors(&self) -> Vec<super::WebNetworkError> {
        let mut out: Vec<super::WebNetworkError> = self
            .network_errors
            .iter()
            .take(super::MAX_SNAPSHOT_TELEMETRY_ERRORS)
            .cloned()
            .collect();
        if let Some(ref snap) = self.dom_snapshot {
            for item in &snap.network_errors {
                if out.len() >= super::MAX_SNAPSHOT_TELEMETRY_ERRORS {
                    break;
                }
                if !out.contains(item) {
                    out.push(item.clone());
                }
            }
        }
        out
    }

    /// Synchronizes session-level console and network error telemetry into `self.dom_snapshot`.
    pub fn sync_telemetry_into_snapshot(&mut self) {
        let console_errors = self.collected_console_errors();
        let network_errors = self.collected_network_errors();
        if let Some(ref mut snap) = self.dom_snapshot {
            snap.console_errors = console_errors;
            snap.network_errors = network_errors;
        }
    }
}
