#![forbid(unsafe_code)]
//! Persistent per-session `boa_engine::Context` worker pool (`dom-js` feature flag).

use std::collections::HashMap;

use boa_engine::{Context, JsError, JsValue, NativeFunction, Source, js_string};

use super::{
    DomJsError, DomJsLimits, DomTree, MAX_BOA_SESSIONS,
    host_ops::{ActiveHostState, SafeHostScope, host_dispatch_native},
    js_bootstrap::{BOA_DOM_BOOTSTRAP_JS, HOST_DISPATCH_FN_NAME},
};
use crate::tools::{
    webview::{
        ConsoleLogRecord, MAX_SNAPSHOT_TELEMETRY_ERRORS, RuntimeErrorRecord, WebNetworkError,
        WebViewSession, WebViewTabState,
    },
    webview_js_hooks::WebSandboxJsHookRegistry,
    webview_runtime::neutralize_page_text,
};

struct SessionSnapshotTransfer {
    session_id: String,
    page_url: Option<String>,
    html_source: String,
    local_storage: HashMap<String, String>,
    cookies: HashMap<String, String>,
    scroll_x: f64,
    scroll_y: f64,
    existing_tab_count: usize,
    allow_custom_host_apis: bool,
    js_hooks: WebSandboxJsHookRegistry,
    last_host_rpc_result: Option<serde_json::Value>,
}

impl SessionSnapshotTransfer {
    fn from_session(session: &WebViewSession) -> Self {
        let page_url = session
            .tabs
            .iter()
            .find(|t| t.active)
            .or_else(|| session.tabs.last())
            .map(|t| t.url.clone())
            .filter(|u| !u.trim().is_empty() && u != "about:blank");
        Self {
            session_id: session.session_id.clone(),
            page_url,
            html_source: session
                .html_source
                .as_deref()
                .map_or_else(String::new, str::to_owned),
            local_storage: session.local_storage.clone(),
            cookies: session.cookies.clone(),
            scroll_x: session.scroll_x,
            scroll_y: session.scroll_y,
            existing_tab_count: session.tabs.len(),
            allow_custom_host_apis: session.allow_custom_host_apis,
            js_hooks: session
                .js_hooks
                .clone()
                .unwrap_or_else(WebSandboxJsHookRegistry::shared),
            last_host_rpc_result: session.last_host_rpc_result.clone(),
        }
    }
}

struct SessionSyncBack {
    snapshot: crate::tools::webview::DomSnapshot,
    local_storage: HashMap<String, String>,
    cookies: HashMap<String, String>,
    scroll_x: f64,
    scroll_y: f64,
    new_console_logs: Vec<ConsoleLogRecord>,
    new_network_errors: Vec<WebNetworkError>,
    new_tabs: Vec<WebViewTabState>,
    last_host_rpc_result: Option<serde_json::Value>,
}

impl SessionSyncBack {
    fn apply_to(self, session: &mut WebViewSession) {
        session.dom_snapshot = Some(self.snapshot);
        session.local_storage = self.local_storage;
        session.cookies = self.cookies;
        session.scroll_x = self.scroll_x;
        session.scroll_y = self.scroll_y;
        session
            .window_state
            .insert("scrollX".to_owned(), serde_json::Value::from(self.scroll_x));
        session
            .window_state
            .insert("scrollY".to_owned(), serde_json::Value::from(self.scroll_y));
        for mut log in self.new_console_logs {
            let base = match i64::try_from(session.console_logs.len()) {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!(error = %err, "console_logs len overflowed i64");
                    i64::MAX
                }
            };
            log.timestamp_ms = base.saturating_add(1);
            session.console_logs.push(log);
        }
        for net_err in self.new_network_errors {
            if session.network_errors.len() >= MAX_SNAPSHOT_TELEMETRY_ERRORS {
                break;
            }
            session.network_errors.push(net_err);
        }
        session.tabs.extend(self.new_tabs);
        session.last_host_rpc_result = self.last_host_rpc_result;
        session.sync_telemetry_into_snapshot();
    }
}

struct BoaSessionRuntime {
    ctx: Context,
    dom: DomTree,
    installed_hooks_bootstrap: String,
}

impl BoaSessionRuntime {
    fn create(html: &str, limits: DomJsLimits) -> Result<Self, DomJsError> {
        let mut ctx = Context::default();
        apply_limits(&mut ctx, limits);
        let native_fn = NativeFunction::from_copy_closure(host_dispatch_native);
        ctx.register_global_callable(js_string!(HOST_DISPATCH_FN_NAME), 2, native_fn)
            .map_err(|err| classify_boa_error(&err, limits))?;
        ctx.eval(Source::from_bytes(BOA_DOM_BOOTSTRAP_JS))
            .map_err(|err| classify_boa_error(&err, limits))?;
        let dom = DomTree::from_html(html, limits.max_dom_nodes, limits.max_dom_text_bytes);
        Ok(Self {
            ctx,
            dom,
            installed_hooks_bootstrap: String::new(),
        })
    }

    fn ensure_hooks_installed(
        &mut self,
        hooks_js: &str,
        limits: DomJsLimits,
    ) -> Result<(), DomJsError> {
        if hooks_js.is_empty() || hooks_js == self.installed_hooks_bootstrap {
            return Ok(());
        }
        self.ctx
            .eval(Source::from_bytes(hooks_js))
            .map_err(|err| classify_boa_error(&err, limits))?;
        hooks_js.clone_into(&mut self.installed_hooks_bootstrap);
        Ok(())
    }

    fn format_js_value(&mut self, value: &JsValue) -> String {
        if value.is_undefined() {
            return "undefined".to_owned();
        }
        if value.is_null() {
            return "null".to_owned();
        }
        if let Some(s) = value.as_string() {
            return s.to_std_string_escaped();
        }
        match self
            .ctx
            .global_object()
            .get(js_string!("__flmFormatValue"), &mut self.ctx)
        {
            Ok(fmt_fn_val) => {
                if let Some(callable) = fmt_fn_val.as_callable() {
                    match callable.call(
                        &JsValue::undefined(),
                        std::slice::from_ref(value),
                        &mut self.ctx,
                    ) {
                        Ok(formatted) => match formatted.to_string(&mut self.ctx) {
                            Ok(js_s) => return js_s.to_std_string_escaped(),
                            Err(err) => {
                                tracing::trace!(error = %err, "failed converting formatted JsValue to string");
                            }
                        },
                        Err(err) => {
                            tracing::trace!(error = %err, "__flmFormatValue threw while formatting value");
                        }
                    }
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "__flmFormatValue lookup failed");
            }
        }
        match value.to_string(&mut self.ctx) {
            Ok(s) => s.to_std_string_escaped(),
            Err(err) => {
                tracing::trace!(error = %err, "failed converting JsValue to string");
                "undefined".to_owned()
            }
        }
    }
}

fn apply_limits(ctx: &mut Context, limits: DomJsLimits) {
    let rt = ctx.runtime_limits_mut();
    rt.set_loop_iteration_limit(limits.max_loop_iterations);
    rt.set_recursion_limit(limits.max_recursion_depth);
    rt.set_stack_size_limit(limits.max_stack_size);
}

fn classify_boa_error(err: &JsError, limits: DomJsLimits) -> DomJsError {
    let msg = err.to_string();
    if msg.contains("maximum number of iteration loops") {
        return DomJsError::FuelExhausted {
            limit: limits.max_loop_iterations,
        };
    }
    if msg.contains("recursive calls") {
        return DomJsError::RecursionLimitExceeded {
            limit: limits.max_recursion_depth,
        };
    }
    if msg.contains("maximum stack size") {
        return DomJsError::StackLimitExceeded {
            limit: limits.max_stack_size,
        };
    }
    if msg.contains("HostOpLimitExceeded:") {
        return DomJsError::HostOpLimitExceeded {
            limit: limits.max_host_ops,
        };
    }
    if msg.contains("MemoryLimitExceeded:") {
        return DomJsError::MemoryLimitExceeded { details: msg };
    }
    DomJsError::ScriptError(msg)
}

enum WorkerOp {
    ResetDocument {
        transfer: SessionSnapshotTransfer,
        limits: DomJsLimits,
    },
    EvalScript {
        transfer: SessionSnapshotTransfer,
        script: String,
        limits: DomJsLimits,
    },
    DispatchClick {
        transfer: SessionSnapshotTransfer,
        selector: Option<String>,
        limits: DomJsLimits,
    },
    DispatchInput {
        transfer: SessionSnapshotTransfer,
        selector: String,
        value: String,
        limits: DomJsLimits,
    },
    CloseSession {
        session_id: String,
    },
}

type HostOutcome<T> = Result<(T, Box<SessionSyncBack>), (DomJsError, Option<Box<SessionSyncBack>>)>;

enum WorkerResult {
    ResetOk(Box<SessionSyncBack>),
    Eval(HostOutcome<String>),
    Click(HostOutcome<bool>),
    Input(HostOutcome<bool>),
    Closed,
}

struct SessionStore {
    sessions: HashMap<String, BoaSessionRuntime>,
    lru: Vec<String>,
}

impl SessionStore {
    fn new() -> Self {
        Self {
            sessions: HashMap::new(),
            lru: Vec::new(),
        }
    }

    fn touch_lru(&mut self, session_id: &str) {
        self.lru.retain(|id| id != session_id);
        self.lru.push(session_id.to_owned());
        while self.lru.len() > MAX_BOA_SESSIONS {
            if let Some(evicted) = self.lru.first().cloned() {
                self.lru.remove(0);
                self.sessions.remove(&evicted);
            }
        }
    }

    fn ensure_session(
        &mut self,
        transfer: &SessionSnapshotTransfer,
        limits: DomJsLimits,
    ) -> Result<&mut BoaSessionRuntime, DomJsError> {
        let sid = transfer.session_id.clone();
        if !self.sessions.contains_key(&sid) {
            let runtime = BoaSessionRuntime::create(&transfer.html_source, limits)?;
            self.sessions.insert(sid.clone(), runtime);
        }
        self.touch_lru(&sid);
        self.sessions.get_mut(&sid).ok_or_else(|| {
            DomJsError::ScriptError("internal error: Boa session vanished".to_owned())
        })
    }

    fn run_with_host<F, T>(
        &mut self,
        transfer: SessionSnapshotTransfer,
        limits: DomJsLimits,
        action: F,
    ) -> HostOutcome<T>
    where
        F: FnOnce(&mut BoaSessionRuntime, DomJsLimits) -> Result<T, DomJsError>,
    {
        let hooks_js = transfer.js_hooks.render_bootstrap_js();
        let runtime = match self.ensure_session(&transfer, limits) {
            Ok(rt) => rt,
            Err(err) => return Err((err, None)),
        };
        apply_limits(&mut runtime.ctx, limits);
        let mut dom = std::mem::replace(
            &mut runtime.dom,
            DomTree::new(limits.max_dom_nodes, limits.max_dom_text_bytes),
        );
        dom.set_limits(limits.max_dom_nodes, limits.max_dom_text_bytes);
        let host_state = ActiveHostState {
            session_id: transfer.session_id,
            page_url: transfer.page_url,
            dom,
            local_storage: transfer.local_storage,
            cookies: transfer.cookies,
            scroll_x: transfer.scroll_x,
            scroll_y: transfer.scroll_y,
            console_logs: Vec::new(),
            network_errors: Vec::new(),
            opened_tabs: Vec::new(),
            existing_tab_count: transfer.existing_tab_count,
            allow_custom_host_apis: transfer.allow_custom_host_apis,
            js_hooks: transfer.js_hooks,
            last_host_rpc_result: transfer.last_host_rpc_result,
            host_ops_used: 0,
            max_host_ops: limits.max_host_ops,
        };

        let scope = SafeHostScope::install(host_state);
        let hook_res = runtime.ensure_hooks_installed(&hooks_js, limits);
        let outcome = match hook_res {
            Ok(()) => action(runtime, limits),
            Err(err) => Err(err),
        };
        let Some(mut returned_host) = scope.take() else {
            return Err((
                DomJsError::ScriptError("DOM host state lost during execution".to_owned()),
                None,
            ));
        };
        let snapshot = returned_host.dom.to_dom_snapshot();
        runtime.dom = returned_host.dom;
        let sync = Box::new(SessionSyncBack {
            snapshot,
            local_storage: returned_host.local_storage,
            cookies: returned_host.cookies,
            scroll_x: returned_host.scroll_x,
            scroll_y: returned_host.scroll_y,
            new_console_logs: returned_host.console_logs,
            new_network_errors: returned_host.network_errors,
            new_tabs: returned_host.opened_tabs,
            last_host_rpc_result: returned_host.last_host_rpc_result,
        });
        match outcome {
            Ok(val) => Ok((val, sync)),
            Err(err) => Err((err, Some(sync))),
        }
    }

    fn execute(&mut self, op: WorkerOp) -> WorkerResult {
        match op {
            WorkerOp::ResetDocument { transfer, limits } => {
                let sid = transfer.session_id.clone();
                let snap = match BoaSessionRuntime::create(&transfer.html_source, limits) {
                    Ok(mut runtime) => {
                        let s = runtime.dom.to_dom_snapshot();
                        self.sessions.insert(sid.clone(), runtime);
                        self.touch_lru(&sid);
                        s
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "failed resetting Boa DOM JS session");
                        let mut dom = DomTree::from_html(
                            &transfer.html_source,
                            limits.max_dom_nodes,
                            limits.max_dom_text_bytes,
                        );
                        dom.to_dom_snapshot()
                    }
                };
                WorkerResult::ResetOk(Box::new(SessionSyncBack {
                    snapshot: snap,
                    local_storage: transfer.local_storage,
                    cookies: transfer.cookies,
                    scroll_x: transfer.scroll_x,
                    scroll_y: transfer.scroll_y,
                    new_console_logs: Vec::new(),
                    new_network_errors: Vec::new(),
                    new_tabs: Vec::new(),
                    last_host_rpc_result: transfer.last_host_rpc_result,
                }))
            }
            WorkerOp::EvalScript {
                transfer,
                script,
                limits,
            } => {
                if script.len() > limits.max_script_bytes {
                    return WorkerResult::Eval(Err((
                        DomJsError::MemoryLimitExceeded {
                            details: format!(
                                "script size ({} B) exceeds max_script_bytes ({} B)",
                                script.len(),
                                limits.max_script_bytes
                            ),
                        },
                        None,
                    )));
                }
                let trimmed_script = script.trim();
                let normalized_script = trimmed_script
                    .strip_prefix("await ")
                    .map_or(script.as_str(), str::trim);
                let res = self.run_with_host(transfer, limits, |rt, lim| {
                    let val = rt
                        .ctx
                        .eval(Source::from_bytes(normalized_script))
                        .map_err(|err| classify_boa_error(&err, lim))?;
                    if let Err(job_err) = rt.ctx.run_jobs() {
                        return Err(classify_boa_error(&job_err, lim));
                    }
                    if let Err(timer_err) = rt
                        .ctx
                        .eval(Source::from_bytes("globalThis.__flmFlushTimers()"))
                    {
                        return Err(classify_boa_error(&timer_err, lim));
                    }
                    let resolved = match val.as_promise() {
                        Some(promise) => match promise.state() {
                            boa_engine::builtins::promise::PromiseState::Fulfilled(inner) => inner,
                            boa_engine::builtins::promise::PromiseState::Rejected(reason) => {
                                let err_msg = rt.format_js_value(&reason);
                                return Err(DomJsError::ScriptError(err_msg));
                            }
                            boa_engine::builtins::promise::PromiseState::Pending => val,
                        },
                        None => val,
                    };
                    Ok(rt.format_js_value(&resolved))
                });
                WorkerResult::Eval(res)
            }
            WorkerOp::DispatchClick {
                transfer,
                selector,
                limits,
            } => {
                let res = self.run_with_host(transfer, limits, |rt, lim| {
                    let call_js = match selector {
                        Some(ref sel) => match serde_json::to_string(sel) {
                            Ok(quoted) => format!("globalThis.__flmDispatchClick({quoted})"),
                            Err(err) => {
                                return Err(DomJsError::ScriptError(format!(
                                    "selector encode error: {err}"
                                )));
                            }
                        },
                        None => "globalThis.__flmDispatchClick(null)".to_owned(),
                    };
                    let val = rt
                        .ctx
                        .eval(Source::from_bytes(&call_js))
                        .map_err(|err| classify_boa_error(&err, lim))?;
                    if let Err(job_err) = rt.ctx.run_jobs() {
                        return Err(classify_boa_error(&job_err, lim));
                    }
                    Ok(val.to_boolean())
                });
                WorkerResult::Click(res)
            }
            WorkerOp::DispatchInput {
                transfer,
                selector,
                value,
                limits,
            } => {
                let res = self.run_with_host(transfer, limits, |rt, lim| {
                    let q_sel = serde_json::to_string(&selector).map_err(|err| {
                        DomJsError::ScriptError(format!("selector encode error: {err}"))
                    })?;
                    let q_val = serde_json::to_string(&value).map_err(|err| {
                        DomJsError::ScriptError(format!("value encode error: {err}"))
                    })?;
                    let call_js = format!("globalThis.__flmDispatchInput({q_sel}, {q_val})");
                    let val = rt
                        .ctx
                        .eval(Source::from_bytes(&call_js))
                        .map_err(|err| classify_boa_error(&err, lim))?;
                    if let Err(job_err) = rt.ctx.run_jobs() {
                        return Err(classify_boa_error(&job_err, lim));
                    }
                    Ok(val.to_boolean())
                });
                WorkerResult::Input(res)
            }
            WorkerOp::CloseSession { session_id } => {
                self.sessions.remove(&session_id);
                self.lru.retain(|id| id != &session_id);
                WorkerResult::Closed
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn dispatch_worker(op: WorkerOp) -> WorkerResult {
    use std::sync::{OnceLock, mpsc};

    type WorkerMsg = (WorkerOp, mpsc::SyncSender<WorkerResult>);
    static WORKER_TX: OnceLock<mpsc::Sender<WorkerMsg>> = OnceLock::new();

    let tx = WORKER_TX.get_or_init(|| {
        let (req_tx, req_rx) = mpsc::channel::<WorkerMsg>();
        let spawn_res = std::thread::Builder::new()
            .name("flm-dom-js-vm".to_owned())
            .spawn(move || {
                let mut store = SessionStore::new();
                while let Ok((job, reply_tx)) = req_rx.recv() {
                    let result = store.execute(job);
                    if let Err(err) = reply_tx.send(result) {
                        tracing::trace!(error = %err, "dom-js caller dropped reply channel");
                    }
                }
            });
        if let Err(err) = spawn_res {
            tracing::error!(error = %err, "failed spawning flm-dom-js-vm worker thread");
        }
        req_tx
    });

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    if let Err(err) = tx.send((op, reply_tx)) {
        return WorkerResult::Eval(Err((
            DomJsError::ScriptError(format!("dom-js worker send failed: {err}")),
            None,
        )));
    }
    match reply_rx.recv() {
        Ok(res) => res,
        Err(err) => WorkerResult::Eval(Err((
            DomJsError::ScriptError(format!("dom-js worker recv failed: {err}")),
            None,
        ))),
    }
}

#[cfg(target_arch = "wasm32")]
fn dispatch_worker(op: WorkerOp) -> WorkerResult {
    use std::cell::RefCell;

    thread_local! {
        static WASM_STORE: RefCell<SessionStore> = RefCell::new(SessionStore::new());
    }
    WASM_STORE.with(|store| store.borrow_mut().execute(op))
}

pub(super) fn reset_document_impl(session: &mut WebViewSession, limits: DomJsLimits) {
    let transfer = SessionSnapshotTransfer::from_session(session);
    if let WorkerResult::ResetOk(sync) =
        dispatch_worker(WorkerOp::ResetDocument { transfer, limits })
    {
        sync.apply_to(session);
    }
}

pub(super) fn eval_script_impl(
    session: &mut WebViewSession,
    script: &str,
    limits: DomJsLimits,
) -> Result<String, DomJsError> {
    let transfer = SessionSnapshotTransfer::from_session(session);
    match dispatch_worker(WorkerOp::EvalScript {
        transfer,
        script: script.to_owned(),
        limits,
    }) {
        WorkerResult::Eval(Ok((val, sync))) => {
            sync.apply_to(session);
            Ok(neutralize_page_text(&val))
        }
        WorkerResult::Eval(Err((err, maybe_sync))) => {
            if let Some(sync) = maybe_sync {
                sync.apply_to(session);
            }
            push_boa_runtime_error(session, &err);
            Err(err)
        }
        _ => Err(DomJsError::ScriptError(
            "unexpected dom-js worker response for eval".to_owned(),
        )),
    }
}

pub(super) fn dispatch_click_impl(
    session: &mut WebViewSession,
    selector: Option<&str>,
    limits: DomJsLimits,
) -> Result<bool, DomJsError> {
    let transfer = SessionSnapshotTransfer::from_session(session);
    match dispatch_worker(WorkerOp::DispatchClick {
        transfer,
        selector: selector.map(str::to_owned),
        limits,
    }) {
        WorkerResult::Click(Ok((found, sync))) => {
            sync.apply_to(session);
            Ok(found)
        }
        WorkerResult::Click(Err((err, maybe_sync))) => {
            if let Some(sync) = maybe_sync {
                sync.apply_to(session);
            }
            push_boa_runtime_error(session, &err);
            Err(err)
        }
        _ => Err(DomJsError::ScriptError(
            "unexpected dom-js worker response for click".to_owned(),
        )),
    }
}

pub(super) fn dispatch_input_impl(
    session: &mut WebViewSession,
    selector: &str,
    value: &str,
    limits: DomJsLimits,
) -> Result<bool, DomJsError> {
    let transfer = SessionSnapshotTransfer::from_session(session);
    match dispatch_worker(WorkerOp::DispatchInput {
        transfer,
        selector: selector.to_owned(),
        value: value.to_owned(),
        limits,
    }) {
        WorkerResult::Input(Ok((found, sync))) => {
            sync.apply_to(session);
            Ok(found)
        }
        WorkerResult::Input(Err((err, maybe_sync))) => {
            if let Some(sync) = maybe_sync {
                sync.apply_to(session);
            }
            push_boa_runtime_error(session, &err);
            Err(err)
        }
        _ => Err(DomJsError::ScriptError(
            "unexpected dom-js worker response for input".to_owned(),
        )),
    }
}

pub(super) fn close_session_impl(session_id: &str) {
    if !matches!(
        dispatch_worker(WorkerOp::CloseSession {
            session_id: session_id.to_owned(),
        }),
        WorkerResult::Closed
    ) {
        tracing::trace!(
            session_id,
            "unexpected dom-js response while closing session"
        );
    }
}

fn push_boa_runtime_error(session: &mut WebViewSession, err: &DomJsError) {
    let msg = neutralize_page_text(&err.to_string());
    let base = match i64::try_from(session.runtime_errors.len()) {
        Ok(v) => v,
        Err(conv_err) => {
            tracing::trace!(error = %conv_err, "runtime_errors len overflowed i64");
            i64::MAX
        }
    };
    let ts = base.saturating_add(1);
    session.runtime_errors.push(RuntimeErrorRecord {
        message: msg.clone(),
        source_line: 1,
        source_column: 1,
        source_url: "dom-js".to_owned(),
        stack_trace: format!("Error: {msg}"),
        timestamp_ms: ts,
    });
    session.sync_telemetry_into_snapshot();
}
