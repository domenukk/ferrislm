#![forbid(unsafe_code)]
//! Stateful embedded `monty` dynamic HTTP route handler for `http.server.HTTPServer`.
//!
//! When a sandboxed Python script registers a custom `BaseHTTPRequestHandler` or
//! `SimpleHTTPRequestHandler` subclass implementing `do_GET`, `do_POST`, `do_PUT`, `do_DELETE`,
//! `do_PATCH`, `do_HEAD`, or `do_OPTIONS`, this module boots a mutex-guarded [`monty::MontyRepl`]
//! session bound to the sandboxed workspace root (`OsBoxVfs` + `CommandSafetyPolicy`) so both
//! module-level in-memory state and sandboxed workspace file/JSON storage persist across requests
//! even after the launching `python` tool invocation returns.

use std::cell::RefCell;
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use monty_types::MontyObject;

/// Sentinel message raised when an inline post-`HTTPServer(...)` network self-test (`urlopen` /
/// `requests.*`) is reached during [`MontyDynamicHttpHandler`] registration-only bootstrap replay.
pub const REGISTRATION_SHORT_CIRCUIT_MSG: &str = "__flm_http_registration_network_short_circuit__";

/// Captured Python script context for starting a dynamic `HTTPServer` handler session.
#[derive(Debug, Clone)]
pub struct PythonHttpScriptContext {
    /// Expanded Python source defining the `RequestHandlerClass` and module state.
    pub expanded_code: String,
    /// Serialized `inputs` dictionary (JSON) passed to `PythonTool`, if any.
    pub inputs_json: Option<serde_json::Value>,
    /// Prior session global variables persisted across `PythonTool` calls, if any.
    pub session_globals: std::collections::BTreeMap<String, serde_json::Value>,
    /// Virtual POSIX `cwd` in effect before the launching script started executing, so scripts
    /// that call `os.chdir("sub")` before `HTTPServer(...)` replay cleanly from the original dir.
    pub initial_cwd: Option<String>,
}

thread_local! {
    static ACTIVE_HTTP_SCRIPT_CONTEXT: RefCell<Option<PythonHttpScriptContext>> =
        const { RefCell::new(None) };
    static HTTP_SERVER_REGISTRATION_ONLY_DEPTH: RefCell<usize> = const { RefCell::new(0) };
    static HTTP_SERVER_REGISTRATION_SHORT_CIRCUITED: RefCell<bool> = const { RefCell::new(false) };
}

/// RAII guard clearing the thread-local [`PythonHttpScriptContext`] on drop.
#[derive(Debug)]
pub struct PythonHttpScriptScope {
    previous: Option<PythonHttpScriptContext>,
}

impl Drop for PythonHttpScriptScope {
    fn drop(&mut self) {
        let prev = self.previous.take();
        ACTIVE_HTTP_SCRIPT_CONTEXT.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

/// Installs `ctx` as the active Python source for dynamic `HTTPServer` handler capture on the
/// current thread.
#[must_use]
pub fn enter_python_http_script_scope(ctx: PythonHttpScriptContext) -> PythonHttpScriptScope {
    let previous = ACTIVE_HTTP_SCRIPT_CONTEXT.with(|slot| slot.borrow_mut().replace(ctx));
    PythonHttpScriptScope { previous }
}

/// Returns the active [`PythonHttpScriptContext`] on the current thread, if any.
#[must_use]
pub fn current_python_http_script_context() -> Option<PythonHttpScriptContext> {
    ACTIVE_HTTP_SCRIPT_CONTEXT.with(|slot| slot.borrow().clone())
}

/// Returns `true` when running inside a [`MontyDynamicHttpHandler`] bootstrap pass where
/// `__flm_http_server_start` records handler registration without binding a second TCP socket.
#[must_use]
pub fn is_http_server_registration_only() -> bool {
    HTTP_SERVER_REGISTRATION_ONLY_DEPTH.with(|d| *d.borrow() > 0)
}

/// Records that a registration-only handler bootstrap stopped cleanly at a post-start virtual
/// HTTP request (`urllib.request.urlopen` / `requests.*`).
pub fn mark_registration_network_short_circuit() {
    HTTP_SERVER_REGISTRATION_SHORT_CIRCUITED.with(|flag| {
        *flag.borrow_mut() = true;
    });
}

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
struct RegistrationOnlyScope {
    prev_short_circuited: bool,
}

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
impl RegistrationOnlyScope {
    fn enter() -> Self {
        HTTP_SERVER_REGISTRATION_ONLY_DEPTH.with(|d| {
            let mut cur = d.borrow_mut();
            *cur = cur.saturating_add(1);
        });
        let prev_short_circuited =
            HTTP_SERVER_REGISTRATION_SHORT_CIRCUITED.with(|flag| flag.replace(false));
        Self {
            prev_short_circuited,
        }
    }

    fn was_short_circuited() -> bool {
        HTTP_SERVER_REGISTRATION_SHORT_CIRCUITED.with(|flag| *flag.borrow())
    }
}

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
impl Drop for RegistrationOnlyScope {
    fn drop(&mut self) {
        HTTP_SERVER_REGISTRATION_SHORT_CIRCUITED.with(|flag| {
            *flag.borrow_mut() = self.prev_short_circuited;
        });
        HTTP_SERVER_REGISTRATION_ONLY_DEPTH.with(|d| {
            let mut cur = d.borrow_mut();
            *cur = cur.saturating_sub(1);
        });
    }
}

/// Builds the synthetic registration-only return dict for `__flm_http_server_start` during worker bootstrap.
#[must_use]
pub fn build_registration_only_start_result(port: u16) -> MontyObject {
    MontyObject::dict(vec![
        (
            MontyObject::string("server_id"),
            MontyObject::string("py_http_worker_bootstrap"),
        ),
        (
            MontyObject::string("port"),
            MontyObject::int(i64::from(port)),
        ),
        (
            MontyObject::string("host"),
            MontyObject::string("127.0.0.1"),
        ),
        (
            MontyObject::string("url"),
            MontyObject::string(format!("http://127.0.0.1:{port}/index.html")),
        ),
        (
            MontyObject::string("base_url"),
            MontyObject::string(format!("http://127.0.0.1:{port}")),
        ),
        (MontyObject::string("is_serving"), MontyObject::bool(true)),
    ])
}

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const HANDLER_SCRIPT_FILENAME: &str = "http_handler.py";
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const DISPATCH_INPUT_VAR: &str = "__flm_http_req";
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const DISPATCH_CALL_SNIPPET: &str = "__flm_dispatch_registered_http_request(__flm_http_req)";
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const VERIFY_REGISTRY_SNIPPET: &str = "len(__FLM_HTTP_HANDLER_REGISTRY)";
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const HANDLER_MAX_MEMORY_BYTES: usize = 64 * 1024 * 1024;
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const HANDLER_MAX_DURATION_SECS: u64 = 10;
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const HANDLER_MAX_RECURSION_DEPTH: usize = 128;
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const HANDLER_MAX_SUSPENSIONS: usize = 4_096;
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const HANDLER_GC_INTERVAL: usize = 256;
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const DEFAULT_HTTP_STATUS_OK: u16 = 200;
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const MIN_HTTP_STATUS_CODE: i64 = 100;
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
const MAX_HTTP_STATUS_CODE: i64 = 599;

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
struct MontyHttpWorkerState {
    repl: Option<monty::MontyRepl>,
    vfs: Arc<dyn flm_box::BoxVfs>,
    env: flm_box::BoxEnv,
    root_path_str: String,
    handler_index: i64,
}

/// Thread-safe [`crate::tools::webview_server::DynamicHttpHandler`] backed by a persistent,
/// sandboxed [`monty::MontyRepl`] VM.
#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
pub struct MontyDynamicHttpHandler {
    workspace_root: PathBuf,
    handler_index: i64,
    state: Mutex<MontyHttpWorkerState>,
}

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
impl std::fmt::Debug for MontyDynamicHttpHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MontyDynamicHttpHandler")
            .field("workspace_root", &self.workspace_root)
            .field("handler_index", &self.handler_index)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
impl MontyDynamicHttpHandler {
    /// Bootstraps a stateful embedded `monty` HTTP handler confined to `sandbox_root` with initial
    /// working directory `serve_dir` and registered handler slot `handler_index`.
    ///
    /// # Errors
    /// Returns an error string if `sandbox_root` cannot be initialized or bootstrapping the handler
    /// script fails in `monty`.
    pub fn bootstrap(
        sandbox_root: &Path,
        serve_dir: &Path,
        handler_index: i64,
        script_ctx: &PythonHttpScriptContext,
    ) -> Result<Arc<Self>, String> {
        let canonical_root =
            flm_config::security::canonicalize_clean(sandbox_root).unwrap_or_else(|err| {
                tracing::debug!(
                    error = %err,
                    root = %sandbox_root.display(),
                    "falling back to raw sandbox_root for MontyDynamicHttpHandler"
                );
                sandbox_root.to_path_buf()
            });
        let canonical_serve =
            flm_config::security::canonicalize_clean(serve_dir).unwrap_or_else(|err| {
                tracing::debug!(
                    error = %err,
                    dir = %serve_dir.display(),
                    "falling back to raw serve_dir for MontyDynamicHttpHandler"
                );
                serve_dir.to_path_buf()
            });
        let canonical_root_str = canonical_root
            .to_str()
            .ok_or_else(|| {
                format!(
                    "non-UTF-8 workspace path unsupported for HTTP handler: {}",
                    canonical_root.display()
                )
            })?
            .to_owned();
        let vfs_impl = flm_box::OsBoxVfs::new(&canonical_root_str);
        let root_str = flm_box::BoxVfs::root_path(&vfs_impl).to_owned();
        let vfs: Arc<dyn flm_box::BoxVfs> = Arc::new(vfs_impl);
        let serve_cwd = match canonical_serve.strip_prefix(&canonical_root) {
            Ok(rel) => {
                let rel_str = rel.to_string_lossy();
                let clean = rel_str.trim_matches('/');
                if clean.is_empty() {
                    root_str.clone()
                } else {
                    format!("{}/{clean}", root_str.trim_end_matches('/'))
                }
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    serve_dir = %canonical_serve.display(),
                    root = %canonical_root.display(),
                    "serve_dir is outside the workspace root; starting HTTP handler at the root"
                );
                root_str.clone()
            }
        };
        let replay_initial_cwd = script_ctx
            .initial_cwd
            .as_deref()
            .filter(|cwd| !cwd.trim().is_empty())
            .map_or_else(|| serve_cwd.clone(), ToOwned::to_owned);
        let mut env = flm_box::BoxEnv::new(&replay_initial_cwd);
        env.sandboxed = true;
        let safety_policy =
            flm_box::CommandSafetyPolicy::new(flm_box::AllowedWorkspaceRoots::new(vec![
                root_str.clone(),
            ]));

        let limits = monty_types::ResourceLimits::default()
            .max_memory(HANDLER_MAX_MEMORY_BYTES)
            .max_feed_duration(std::time::Duration::from_secs(HANDLER_MAX_DURATION_SECS))
            .max_recursion_depth(HANDLER_MAX_RECURSION_DEPTH)
            .max_suspensions(HANDLER_MAX_SUSPENSIONS)
            .gc_interval(HANDLER_GC_INTERVAL);
        let repl = monty::MontyRepl::new(
            HANDLER_SCRIPT_FILENAME,
            monty_types::ResourceTracker::new(limits),
            monty_types::CompileOptions::default(),
        );

        let base_rewritten = crate::tools::python::rewrite_tools_namespace_calls(
            &script_ctx.expanded_code,
            crate::terminal::flm_box::sandboxed_python_tool_names_slice(),
        );
        let rewritten_code = if base_rewritten.contains("class HTTPServer:") {
            base_rewritten
        } else {
            crate::tools::python_bridge::insert_python_preamble_after_header(
                &base_rewritten,
                super::PYTHON_STDLIB_RUNTIME_SOURCE,
            )
        };
        let inputs_obj = match &script_ctx.inputs_json {
            Some(val) => crate::tools::python_bridge::json_to_monty(val),
            None => MontyObject::dict(Vec::new()),
        };
        let mut init_inputs = vec![
            ("inputs".to_owned(), inputs_obj),
            ("tools".to_owned(), MontyObject::dict(Vec::new())),
        ];
        for (k, v) in &script_ctx.session_globals {
            if k != "inputs" && k != "tools" {
                init_inputs.push((k.clone(), crate::tools::python_bridge::json_to_monty(v)));
            }
        }

        let (repl_after_init, init_res, short_circuited) = {
            let _reg_guard = RegistrationOnlyScope::enter();
            let mut stdout_buf = String::new();
            let hooks = crate::terminal::flm_box::BoxPythonExecHooks {
                safety_policy: Some(&safety_policy),
                ..crate::terminal::flm_box::BoxPythonExecHooks::default()
            };
            let (next_repl, res) = crate::terminal::flm_box::drive_box_python_repl_snippet_full(
                repl,
                &rewritten_code,
                init_inputs,
                vfs.as_ref(),
                &mut env,
                &mut stdout_buf,
                hooks,
            );
            (next_repl, res, RegistrationOnlyScope::was_short_circuited())
        };
        if let Err(exc) = init_res {
            let is_expected_short_circuit =
                short_circuited && exc.summary().contains(REGISTRATION_SHORT_CIRCUIT_MSG);
            if !is_expected_short_circuit {
                return Err(format!(
                    "failed initializing dynamic Python HTTP handler: {}",
                    exc.summary()
                ));
            }
            tracing::debug!(
                "stopped dynamic Python HTTP handler bootstrap replay at inline virtual HTTP call"
            );
        }
        env.cwd = serve_cwd;

        let mut verify_stdout = String::new();
        let verify_hooks = crate::terminal::flm_box::BoxPythonExecHooks {
            safety_policy: Some(&safety_policy),
            ..crate::terminal::flm_box::BoxPythonExecHooks::default()
        };
        let (verified_repl, count_res) =
            crate::terminal::flm_box::drive_box_python_repl_snippet_full(
                repl_after_init,
                VERIFY_REGISTRY_SNIPPET,
                Vec::new(),
                vfs.as_ref(),
                &mut env,
                &mut verify_stdout,
                verify_hooks,
            );
        let registered_count = match count_res {
            Ok(obj) => match obj.as_ref().as_int() {
                Some(count) => count,
                None => {
                    return Err(
                        "dynamic Python HTTP handler registry probe returned a non-integer count"
                            .to_owned(),
                    );
                }
            },
            Err(exc) => {
                return Err(format!(
                    "dynamic Python HTTP handler registry missing after bootstrap: {}",
                    exc.summary()
                ));
            }
        };
        if registered_count <= 0 {
            return Err(
                "dynamic Python HTTP handler script did not register any RequestHandlerClass"
                    .to_owned(),
            );
        }
        let effective_index = if handler_index >= 0 && handler_index < registered_count {
            handler_index
        } else {
            registered_count - 1
        };

        Ok(Arc::new(Self {
            workspace_root: canonical_root,
            handler_index: effective_index,
            state: Mutex::new(MontyHttpWorkerState {
                repl: Some(verified_repl),
                vfs,
                env,
                root_path_str: root_str,
                handler_index: effective_index,
            }),
        }))
    }
}

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
impl crate::tools::webview_server::DynamicHttpHandler for MontyDynamicHttpHandler {
    fn handle_request(
        &self,
        req: &crate::tools::webview_server::DynamicHttpRequest,
    ) -> Result<crate::tools::webview_server::DynamicHttpOutcome, String> {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(
                    "MontyDynamicHttpHandler mutex poisoned; recovering state for request"
                );
                poisoned.into_inner()
            }
        };
        let Some(repl) = guard.repl.take() else {
            return Err("MontyDynamicHttpHandler REPL state unavailable".to_owned());
        };

        let headers_list = MontyObject::list(req.headers.iter().map(|(k, v)| {
            MontyObject::list([
                MontyObject::string(k.as_str()),
                MontyObject::string(v.as_str()),
            ])
        }));
        let req_dict = MontyObject::dict(vec![
            (
                MontyObject::string("handler_index"),
                MontyObject::int(guard.handler_index),
            ),
            (
                MontyObject::string("method"),
                MontyObject::string(req.method.as_str()),
            ),
            (
                MontyObject::string("path"),
                MontyObject::string(req.path.as_str()),
            ),
            (MontyObject::string("headers"), headers_list),
            (
                MontyObject::string("body"),
                MontyObject::bytes(req.body.clone()),
            ),
        ]);

        let vfs = Arc::clone(&guard.vfs);
        let safety_policy =
            flm_box::CommandSafetyPolicy::new(flm_box::AllowedWorkspaceRoots::new(vec![
                guard.root_path_str.clone(),
            ]));
        let mut stdout_buf = String::new();
        let hooks = crate::terminal::flm_box::BoxPythonExecHooks {
            safety_policy: Some(&safety_policy),
            ..crate::terminal::flm_box::BoxPythonExecHooks::default()
        };
        let (next_repl, dispatch_res) =
            crate::terminal::flm_box::drive_box_python_repl_snippet_full(
                repl,
                DISPATCH_CALL_SNIPPET,
                vec![(DISPATCH_INPUT_VAR.to_owned(), req_dict)],
                vfs.as_ref(),
                &mut guard.env,
                &mut stdout_buf,
                hooks,
            );
        guard.repl = Some(next_repl);
        drop(guard);

        let ret_obj = dispatch_res.map_err(|exc| exc.summary())?;
        decode_monty_http_outcome(&ret_obj)
    }
}

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
fn decode_monty_http_outcome(
    obj: &MontyObject,
) -> Result<crate::tools::webview_server::DynamicHttpOutcome, String> {
    use crate::tools::webview_server::{DynamicHttpOutcome, DynamicHttpResponse};

    let Some(pairs) = obj.as_ref().pairs() else {
        return Err("Python HTTP dispatcher returned non-dict result".to_owned());
    };
    let mut fallthrough = false;
    let mut status = DEFAULT_HTTP_STATUS_OK;
    let mut headers: Vec<(String, String)> = Vec::new();
    let mut body: Vec<u8> = Vec::new();

    for (k, v) in pairs {
        let Some(key) = k.as_str() else {
            continue;
        };
        match key {
            "fallthrough" => {
                if let Some(flag) = v.as_bool() {
                    fallthrough = flag;
                }
            }
            "status" => {
                if let Some(code) = v.as_int()
                    && (MIN_HTTP_STATUS_CODE..=MAX_HTTP_STATUS_CODE).contains(&code)
                    && let Ok(parsed) = u16::try_from(code)
                {
                    status = parsed;
                }
            }
            "headers" => {
                if let Some(items) = v.items() {
                    for pair_ref in items {
                        if let Some(kv) = pair_ref.items()
                            && let (Some(hk), Some(hv)) = (kv.first(), kv.get(1))
                        {
                            let k_str = hk.as_str().map_or_else(|| hk.to_string(), str::to_owned);
                            let v_str = hv.as_str().map_or_else(|| hv.to_string(), str::to_owned);
                            headers.push((k_str, v_str));
                        }
                    }
                }
            }
            "body" => {
                if let Some(raw_bytes) = extract_object_ref_bytes(v) {
                    body = raw_bytes;
                } else if let Some(text) = v.as_str() {
                    body = text.as_bytes().to_vec();
                }
            }
            _ => {}
        }
    }

    if fallthrough {
        Ok(DynamicHttpOutcome::FallThroughToStatic)
    } else {
        Ok(DynamicHttpOutcome::Respond(DynamicHttpResponse {
            status,
            headers,
            body,
        }))
    }
}

#[cfg(all(feature = "tool-webview", not(target_arch = "wasm32")))]
fn extract_object_ref_bytes(val: monty_types::ObjectRef<'_>) -> Option<Vec<u8>> {
    let owned = val.to_owned();
    match monty_types::unstable::root_node(&owned) {
        monty_types::unstable::MontyNode::Bytes(b) => Some(b.clone()),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpHandlerBaseKind {
    Simple,
    Base,
}

impl HttpHandlerBaseKind {
    const fn marker(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::Base => "base",
        }
    }
}

fn classify_http_handler_base(
    raw_base: &str,
    simple_aliases: &[String],
    base_aliases: &[String],
) -> Option<HttpHandlerBaseKind> {
    let b = raw_base.trim();
    if matches!(
        b,
        "SimpleHTTPRequestHandler"
            | "http.server.SimpleHTTPRequestHandler"
            | "http_server.SimpleHTTPRequestHandler"
            | "socketserver.BaseRequestHandler"
            | "socketserver.StreamRequestHandler"
            | "BaseRequestHandler"
            | "StreamRequestHandler"
    ) || simple_aliases.iter().any(|a| a == b)
    {
        return Some(HttpHandlerBaseKind::Simple);
    }
    if matches!(
        b,
        "BaseHTTPRequestHandler"
            | "http.server.BaseHTTPRequestHandler"
            | "http_server.BaseHTTPRequestHandler"
    ) || base_aliases.iter().any(|a| a == b)
    {
        return Some(HttpHandlerBaseKind::Base);
    }
    None
}

fn is_python_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_handler_class_header<'a>(
    trimmed: &'a str,
    simple_aliases: &[String],
    base_aliases: &[String],
) -> Option<(&'a str, HttpHandlerBaseKind)> {
    let rest = trimmed.strip_prefix("class ")?;
    let open = rest.find('(')?;
    let class_name = rest.get(..open)?.trim();
    if !is_python_ident(class_name) {
        return None;
    }
    let after_open = rest.get(open + 1..)?;
    let close = after_open.find(')')?;
    let base_expr = after_open.get(..close)?.trim();
    let tail = after_open.get(close + 1..)?.trim();
    if tail != ":" && !tail.starts_with(": #") && !tail.starts_with(":#") {
        return None;
    }
    let kind = classify_http_handler_base(base_expr, simple_aliases, base_aliases)?;
    Some((class_name, kind))
}

fn record_handler_import_aliases(
    trimmed: &str,
    simple_aliases: &mut Vec<String>,
    base_aliases: &mut Vec<String>,
) {
    let Some((lhs, rhs)) = trimmed.split_once('=') else {
        return;
    };
    let alias = lhs.trim();
    let target = rhs.trim();
    if !is_python_ident(alias) {
        return;
    }
    if target.ends_with("SimpleHTTPRequestHandler") {
        simple_aliases.push(alias.to_owned());
    } else if target.ends_with("BaseHTTPRequestHandler") {
        base_aliases.push(alias.to_owned());
    }
}

fn rewrite_handler_super_calls(line: &str) -> String {
    const SUPER_CALL_PREFIX: &str = "super().";
    if !line.contains(SUPER_CALL_PREFIX) {
        return line.to_owned();
    }
    let mut out = String::with_capacity(line.len() + 32);
    let mut rest = line;
    while let Some(pos) = rest.find(SUPER_CALL_PREFIX) {
        out.push_str(&rest[..pos]);
        let after_prefix = &rest[pos + SUPER_CALL_PREFIX.len()..];
        let Some(open_paren) = after_prefix.find('(') else {
            out.push_str(SUPER_CALL_PREFIX);
            rest = after_prefix;
            continue;
        };
        let method_name = &after_prefix[..open_paren];
        if !is_python_ident(method_name) {
            out.push_str(SUPER_CALL_PREFIX);
            rest = after_prefix;
            continue;
        }
        let target_method = if method_name == "__init__" {
            "_flm_super_init"
        } else {
            method_name
        };
        let after_open = &after_prefix[open_paren + 1..];
        if let Some(after_empty) = after_open.strip_prefix(')') {
            out.push_str("SimpleHTTPRequestHandler.");
            out.push_str(target_method);
            out.push_str("(self)");
            rest = after_empty;
        } else {
            out.push_str("SimpleHTTPRequestHandler.");
            out.push_str(target_method);
            out.push_str("(self, ");
            rest = after_open;
        }
    }
    out.push_str(rest);
    out
}

fn count_triple_delim(line: &str, delim: &str) -> usize {
    line.matches(delim).count()
}

/// Lowers HTTP request handler subclasses into inheritance-free Monty classes.
///
/// Rewrites `BaseHTTPRequestHandler` and `SimpleHTTPRequestHandler` subclasses with full
/// request/response methods and `super().do_GET()` static fallthrough support.
#[must_use]
pub fn lower_http_request_handler_subclasses(code: &str) -> (String, bool) {
    if !code.contains("class ") || !code.contains('(') {
        return (code.to_owned(), false);
    }
    let mut out: Vec<String> = Vec::new();
    let mut simple_aliases: Vec<String> = Vec::new();
    let mut base_aliases: Vec<String> = Vec::new();
    let mut active_triple: Option<&'static str> = None;
    let mut active_handler_indent: Option<usize> = None;
    let mut lowered_any = false;

    for line in code.lines() {
        if let Some(delim) = active_triple {
            out.push(line.to_owned());
            if count_triple_delim(line, delim) % 2 == 1 {
                active_triple = None;
            }
            continue;
        }

        let trimmed = line.trim();
        let indent_len = line.len().saturating_sub(line.trim_start().len());
        let indent = &line[..indent_len];

        if let Some(cls_indent) = active_handler_indent
            && !trimmed.is_empty()
            && !trimmed.starts_with('#')
            && indent_len <= cls_indent
        {
            active_handler_indent = None;
        }

        for stmt in trimmed.split(';') {
            record_handler_import_aliases(stmt.trim(), &mut simple_aliases, &mut base_aliases);
        }

        if let Some((class_name, base_kind)) =
            parse_handler_class_header(trimmed, &simple_aliases, &base_aliases)
        {
            lowered_any = true;
            active_handler_indent = Some(indent_len);
            out.push(format!("{indent}class {class_name}:"));
            out.push(format!(
                "{indent}    __flm_http_base__ = \"{}\"",
                base_kind.marker()
            ));
            if base_kind == HttpHandlerBaseKind::Simple {
                out.push(format!(
                    "{indent}    extensions_map = dict(SimpleHTTPRequestHandler.extensions_map)"
                ));
            }
            continue;
        }

        let emitted = if active_handler_indent.is_some() {
            rewrite_handler_super_calls(line)
        } else {
            line.to_owned()
        };
        for delim in ["\"\"\"", "'''"] {
            if count_triple_delim(line, delim) % 2 == 1 {
                active_triple = Some(delim);
                break;
            }
        }
        out.push(emitted);
    }

    if !lowered_any {
        return (code.to_owned(), false);
    }
    let mut joined = out.join("\n");
    if code.ends_with('\n') {
        joined.push('\n');
    }
    (joined, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowering_simple_http_handler_injects_extensions_map_and_rewrites_guess_type() {
        let src = "class AppHandler(SimpleHTTPRequestHandler):\n    def do_GET(self):\n        return super().guess_type(self.path)\n";
        let (lowered, changed) = lower_http_request_handler_subclasses(src);
        assert!(changed);
        assert!(lowered.contains("class AppHandler:"));
        assert!(lowered.contains("__flm_http_base__ = \"simple\""));
        assert!(
            lowered.contains("extensions_map = dict(SimpleHTTPRequestHandler.extensions_map)"),
            "expected extensions_map injection in lowered class: {lowered}"
        );
        assert!(
            lowered.contains("SimpleHTTPRequestHandler.guess_type(self, self.path)"),
            "expected super().guess_type rewrite: {lowered}"
        );

        let base_src =
            "class ApiHandler(BaseHTTPRequestHandler):\n    def do_GET(self):\n        pass\n";
        let (base_lowered, base_changed) = lower_http_request_handler_subclasses(base_src);
        assert!(base_changed);
        assert!(!base_lowered.contains("extensions_map"));
    }
}
