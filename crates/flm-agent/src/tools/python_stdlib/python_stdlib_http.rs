#![forbid(unsafe_code)]
//! Sandboxed HTTP server host functions for the embedded Monty Python runtime.
//!
//! Exposes `__flm_http_server_start` and `__flm_http_server_stop` to support
//! `import http.server`, `HTTPServer`, `SimpleHTTPRequestHandler`, `test()`, and `serve()`
//! in sandboxed Python scripts. The server serves the sandboxed workspace directory with live
//! on-the-fly TypeScript and SCSS compilation via `LocalWorkspaceWebServer`.

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
use std::sync::atomic::{AtomicU64, Ordering};

use monty_types::{ExcType, MontyException, MontyObject};

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
use crate::tools::python_stdlib::CURRENT_DIR_STR;
use crate::tools::python_vfs::extract_monty_str;

#[derive(serde::Serialize)]
struct SandboxedHttpServerStartOutput {
    server_id: String,
    port: i64,
    host: &'static str,
    url: String,
    base_url: String,
    is_serving: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    root_hint: Option<String>,
}

/// Host function identifier for starting the sandboxed HTTP server.
pub const FN_HTTP_SERVER_START: &str = "__flm_http_server_start";
/// Host function identifier for stopping the sandboxed HTTP server.
pub const FN_HTTP_SERVER_STOP: &str = "__flm_http_server_stop";

const LOOPBACK_HOST: &str = "127.0.0.1";
const DEFAULT_ENTRY_HTML: &str = "index.html";
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const SERVER_ID_PREFIX: &str = "py_http_srv_";
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const MIN_VALID_PORT: i64 = 1;
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const MAX_VALID_PORT: i64 = 65_535;

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
static HTTP_SERVER_COUNTER: AtomicU64 = AtomicU64::new(1);

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
fn compute_missing_index_root_hint(resolved_dir: &std::path::Path) -> Option<String> {
    if resolved_dir.join(DEFAULT_ENTRY_HTML).is_file() {
        return None;
    }
    let entries = match std::fs::read_dir(resolved_dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::debug!(error = %err, dir = %resolved_dir.display(), "skipping root_hint dir scan");
            return None;
        }
    };
    let mut candidates = Vec::new();
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        let name_os = entry.file_name();
        let name = name_os.to_string_lossy();
        if !name.starts_with('.') && path.is_dir() && path.join(DEFAULT_ENTRY_HTML).is_file() {
            candidates.push(name.into_owned());
        }
    }
    candidates.sort();
    if candidates.len() == 1 {
        candidates.into_iter().next()
    } else {
        None
    }
}

/// Starts a sandboxed HTTP server for the workspace root or subdirectory.
///
/// # Errors
/// Returns [`MontyException`] if the path escapes the sandbox or if server binding fails.
pub fn execute_sandboxed_http_server_start(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    args: &[MontyObject],
) -> Result<MontyObject, MontyException> {
    #[cfg(not(all(feature = "tool-webview", not(target_arch = "wasm32"))))]
    {
        tracing::debug!(
            tool = %tool_name,
            root = %sandbox.root().display(),
            argc = args.len(),
            "http.server start rejected on wasm32 or without tool-webview"
        );
        Err(MontyException::new(
            ExcType::OSError,
            Some(
                "http.server background HTTP server requires a native build with 'tool-webview' enabled"
                    .to_owned(),
            ),
        ))
    }
    #[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
    {
        let _host_arg = args
            .first()
            .and_then(extract_monty_str)
            .unwrap_or_else(|| LOOPBACK_HOST.to_owned());
        let port_arg = match args.get(1).and_then(|v| v.as_ref().as_int()) {
            Some(i) if (MIN_VALID_PORT..=MAX_VALID_PORT).contains(&i) => match u16::try_from(i) {
                Ok(p) => Some(p),
                Err(err) => {
                    tracing::debug!(error = %err, "invalid port conversion");
                    None
                }
            },
            _ => None,
        };
        let dir_arg = args
            .get(2)
            .and_then(extract_monty_str)
            .unwrap_or_else(|| CURRENT_DIR_STR.to_owned());
        let handler_index = args.get(3).and_then(|v| v.as_ref().as_int()).unwrap_or(-1);

        if crate::tools::python_stdlib::is_http_server_registration_only() {
            return Ok(
                crate::tools::python_stdlib::build_registration_only_start_result(
                    port_arg.unwrap_or(0),
                ),
            );
        }

        let resolved_dir = sandbox
            .resolve_path(tool_name, &dir_arg)
            .map_err(|err| MontyException::new(ExcType::PermissionError, Some(err.to_string())))?;

        let dynamic_handler: Option<
            std::sync::Arc<dyn crate::tools::webview_server::DynamicHttpHandler>,
        > = if handler_index >= 0 {
            let script_ctx = crate::tools::python_stdlib::current_python_http_script_context()
                .ok_or_else(|| {
                    MontyException::new(
                        ExcType::OSError,
                        Some(
                            "custom HTTPServer handler requires an active Python script context"
                                .to_owned(),
                        ),
                    )
                })?;
            let handler = crate::tools::python_stdlib::MontyDynamicHttpHandler::bootstrap(
                sandbox.root(),
                &resolved_dir,
                handler_index,
                &script_ctx,
            )
            .map_err(|msg| MontyException::new(ExcType::OSError, Some(msg)))?;
            Some(handler)
        } else {
            None
        };

        let root_hint = compute_missing_index_root_hint(&resolved_dir);
        let server_seq = HTTP_SERVER_COUNTER.fetch_add(1, Ordering::Relaxed);
        let server_id = format!("{SERVER_ID_PREFIX}{server_seq}");
        let server = crate::tools::WebViewSessionRegistry::shared()
            .start_session_server_with_handler(
                &server_id,
                resolved_dir,
                crate::tools::webview_backend::WebSandboxJsHookRegistry::shared(),
                true,
                port_arg,
                dynamic_handler,
            )
            .map_err(|msg| {
                MontyException::new(
                    ExcType::OSError,
                    Some(format!("failed to start http.server: {msg}")),
                )
            })?;

        let port_i64 = i64::from(server.port());
        let val = serde_json::to_value(SandboxedHttpServerStartOutput {
            server_id,
            port: port_i64,
            host: LOOPBACK_HOST,
            url: server.url_for(DEFAULT_ENTRY_HTML),
            base_url: server.base_url(),
            is_serving: true,
            root_hint: root_hint.map(|sub| {
                format!(
                    "[http.server] Serving root has no {DEFAULT_ENTRY_HTML}, found '{sub}/{DEFAULT_ENTRY_HTML}' (currently at http://{LOOPBACK_HOST}:{port_i64}/{sub}/{DEFAULT_ENTRY_HTML}). Run os.chdir('{sub}') before HTTPServer or pass directory='{sub}' to serve '/' from '{sub}'."
                )
            }),
        })
        .map_err(|err| {
            MontyException::new(
                ExcType::RuntimeError,
                Some(format!(
                    "failed serializing SandboxedHttpServerStartOutput: {err}"
                )),
            )
        })?;

        Ok(crate::tools::python_bridge::json_to_monty(&val))
    }
}

/// Stops an active sandboxed HTTP server by `server_id`.
///
/// # Errors
/// Returns [`MontyException`] if the operation fails.
pub fn execute_sandboxed_http_server_stop(
    args: &[MontyObject],
) -> Result<MontyObject, MontyException> {
    #[cfg(not(all(feature = "tool-webview", not(target_arch = "wasm32"))))]
    {
        tracing::debug!(
            argc = args.len(),
            "http.server stop no-op on wasm32 or without tool-webview"
        );
        Ok(MontyObject::bool(true))
    }
    #[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
    {
        let stopped = match args.first().and_then(extract_monty_str) {
            Some(server_id) if !server_id.is_empty() => {
                crate::tools::WebViewSessionRegistry::shared().stop_session_server(&server_id)
            }
            _ => false,
        };
        Ok(MontyObject::bool(stopped))
    }
}

/// Parses `python3 -m http.server [args...]` CLI arguments into `(port, bind, directory)`.
#[must_use]
pub fn parse_http_server_module_args(mod_args: &[String]) -> (u16, String, String) {
    let mut port: u16 = 8000;
    let mut bind = "127.0.0.1".to_owned();
    let mut directory = ".".to_owned();
    let mut idx = 0usize;
    while let Some(arg_str) = mod_args.get(idx) {
        let arg = arg_str.as_str();
        if (arg == "-b" || arg == "--bind")
            && let Some(val) = mod_args.get(idx + 1)
        {
            bind.clone_from(val);
            idx += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--bind=") {
            val.clone_into(&mut bind);
            idx += 1;
            continue;
        }
        if (arg == "-d" || arg == "--directory")
            && let Some(val) = mod_args.get(idx + 1)
        {
            directory.clone_from(val);
            idx += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--directory=") {
            val.clone_into(&mut directory);
            idx += 1;
            continue;
        }
        if (arg == "-p" || arg == "--protocol") && mod_args.get(idx + 1).is_some() {
            idx += 2;
            continue;
        }
        if !arg.starts_with('-')
            && let Ok(parsed_port) = arg.parse::<u16>()
        {
            port = parsed_port;
        }
        idx += 1;
    }
    (port, bind, directory)
}

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
fn materialize_vfs_http_root(
    vfs: &dyn flm_box::BoxVfs,
    resolved_vfs_dir: &str,
) -> std::path::PathBuf {
    if let Some(host_root) = vfs.host_root() {
        let vfs_root = vfs.root_path().trim_end_matches('/');
        let rel_sub = resolved_vfs_dir
            .strip_prefix(vfs_root)
            .unwrap_or("")
            .trim_start_matches('/');
        return if rel_sub.is_empty() {
            host_root.to_path_buf()
        } else {
            host_root.join(rel_sub)
        };
    }
    let temp_dir = std::env::temp_dir().join(format!(
        "flm_box_http_vfs_{}",
        flm_common::Clock::now_epoch_ms()
    ));
    if let Err(err) = std::fs::create_dir_all(&temp_dir) {
        tracing::debug!(error = %err, "failed creating temp_dir for VFS http.server");
    }
    match vfs.snapshot_files() {
        Ok(snap) => {
            let prefix = if resolved_vfs_dir == "/" {
                String::new()
            } else {
                resolved_vfs_dir.trim_end_matches('/').to_owned()
            };
            for (abs_p, bytes) in snap {
                if let Some(rel) = abs_p.strip_prefix(&prefix) {
                    let clean_rel = rel.trim_start_matches('/');
                    if !clean_rel.is_empty() {
                        let dest = temp_dir.join(clean_rel);
                        if let Some(parent) = dest.parent()
                            && let Err(err) = std::fs::create_dir_all(parent)
                        {
                            tracing::trace!(error = %err, "failed creating VFS http parent dir");
                        }
                        if let Err(err) = std::fs::write(dest, bytes) {
                            tracing::trace!(error = %err, "failed writing VFS http snapshot file");
                        }
                    }
                }
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "failed snapshotting VFS files for http.server");
        }
    }
    temp_dir
}

/// Starts a sandboxed HTTP server from `flm-box` Python over `BoxVfs` (`OsBoxVfs` or `InMemoryBoxVfs`).
///
/// # Errors
/// Returns [`MontyException`] if directory resolution or server startup fails.
pub fn execute_box_vfs_http_server_start(
    args: &[MontyObject],
    vfs: &dyn flm_box::BoxVfs,
    env: &flm_box::BoxEnv,
) -> Result<MontyObject, MontyException> {
    let dir_arg = args
        .get(2)
        .and_then(extract_monty_str)
        .unwrap_or_else(|| ".".to_owned());
    if crate::tools::python_stdlib::is_http_server_registration_only() {
        let port_hint = match args.get(1).and_then(|v| v.as_ref().as_int()) {
            Some(i) => u16::try_from(i).unwrap_or(0),
            None => 0,
        };
        return Ok(crate::tools::python_stdlib::build_registration_only_start_result(port_hint));
    }
    let resolved_vfs_dir = env
        .resolve_path(&dir_arg)
        .map_err(|err| MontyException::new(ExcType::OSError, Some(err.to_string())))?;

    #[cfg(feature = "tool-webview")]
    match flm_box::normalize_vfs_path(&resolved_vfs_dir, "index.html") {
        Ok(index_vfs) => match vfs.read_to_string(&index_vfs) {
            Ok(html) => {
                crate::tools::WebViewSessionRegistry::shared().set_html_source("default", html);
            }
            Err(err) => {
                tracing::trace!(error = %err, "no index.html in VFS directory for http.server");
            }
        },
        Err(err) => {
            tracing::trace!(error = %err, "failed normalizing index.html path for http.server");
        }
    }

    #[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
    {
        let root_path = materialize_vfs_http_root(vfs, &resolved_vfs_dir);
        let sandbox = crate::tools::FsSandbox::new(&root_path)
            .map_err(|err| MontyException::new(ExcType::OSError, Some(err.to_string())))?;
        let mut adjusted_args = args.to_vec();
        if let Some(slot) = adjusted_args.get_mut(2) {
            *slot = MontyObject::string(".");
        }
        let started_obj = execute_sandboxed_http_server_start(
            &sandbox,
            &crate::types::ToolName::new("python"),
            &adjusted_args,
        )?;
        let json_val = crate::tools::python_bridge::monty_to_json(&started_obj);
        if let Some(port) = json_val.get("port").and_then(serde_json::Value::as_u64) {
            register_vfs_loopback_routes_for_port(vfs, &resolved_vfs_dir, port);
        }
        Ok(started_obj)
    }
    #[cfg(not(all(feature = "tool-webview", not(target_arch = "wasm32"))))]
    {
        let port = match args.get(1).and_then(|v| v.as_ref().as_int()) {
            Some(i) if i > 0 => u64::try_from(i).unwrap_or(8000),
            _ => 8000,
        };
        register_vfs_loopback_routes_for_port(vfs, &resolved_vfs_dir, port);
        let port_i64 = i64::try_from(port).unwrap_or(8000);
        let val = serde_json::to_value(SandboxedHttpServerStartOutput {
            server_id: format!("vfs_http_{port}"),
            port: port_i64,
            host: LOOPBACK_HOST,
            url: format!("http://{LOOPBACK_HOST}:{port}/{DEFAULT_ENTRY_HTML}"),
            base_url: format!("http://{LOOPBACK_HOST}:{port}"),
            is_serving: true,
            root_hint: Some(resolved_vfs_dir),
        })
        .map_err(|err| {
            MontyException::new(
                ExcType::RuntimeError,
                Some(format!(
                    "failed serializing SandboxedHttpServerStartOutput: {err}"
                )),
            )
        })?;
        Ok(crate::tools::python_bridge::json_to_monty(&val))
    }
}

fn register_vfs_loopback_routes_for_port(
    vfs: &dyn flm_box::BoxVfs,
    resolved_vfs_dir: &str,
    port: u64,
) {
    let Ok(snap) = vfs.snapshot_files() else {
        return;
    };
    let prefix = if resolved_vfs_dir == "/" {
        String::new()
    } else {
        resolved_vfs_dir.trim_end_matches('/').to_owned()
    };
    for (abs_p, bytes) in snap {
        let Some(rel) = abs_p.strip_prefix(&prefix) else {
            continue;
        };
        let clean_rel = rel.trim_start_matches('/');
        if clean_rel.is_empty() {
            continue;
        }
        for host in ["127.0.0.1", "localhost"] {
            let route = format!("http://{host}:{port}/{clean_rel}");
            let _reg = vfs.register_http_route(&route, bytes.clone());
            if clean_rel == "index.html" {
                let root_slash = format!("http://{host}:{port}/");
                let root_bare = format!("http://{host}:{port}");
                let _r1 = vfs.register_http_route(&root_slash, bytes.clone());
                let _r2 = vfs.register_http_route(&root_bare, bytes.clone());
            }
        }
    }
}
