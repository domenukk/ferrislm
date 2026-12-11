#![forbid(unsafe_code)]
//! Typed DOM host-operation dispatcher called by `boa_engine` (`__flmHostDispatch`).

use std::{cell::RefCell, collections::HashMap};

use boa_engine::{Context, JsArgs as _, JsError, JsNativeError, JsResult, JsString, JsValue};

use super::dom_tree::{DOCUMENT_ROOT_NODE_ID, DomTree};
use crate::tools::{
    webview::{ConsoleLogRecord, WebNetworkError, WebViewTabState},
    webview_js_hooks::WebSandboxJsHookRegistry,
    webview_runtime::neutralize_page_text,
};

#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct HostOpPayload {
    #[serde(default)]
    pub node_id: Option<usize>,
    #[serde(default)]
    pub child_id: Option<usize>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub value: Option<String>,
    #[serde(default)]
    pub selector: Option<String>,
    #[serde(default)]
    pub sub_op: Option<String>,
    #[serde(default)]
    pub x: Option<f64>,
    #[serde(default)]
    pub y: Option<f64>,
    #[serde(default)]
    pub method: Option<String>,
    #[serde(default)]
    pub content_type: Option<String>,
    #[serde(default)]
    pub headers: Vec<(String, String)>,
    #[serde(default)]
    pub body: Option<String>,
}

#[derive(Debug, Default, serde::Serialize)]
pub(super) struct HostOpReply {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    str: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    flag: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    node_id: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    node_ids: Option<Vec<usize>>,
}

impl HostOpReply {
    fn ok_empty() -> Self {
        Self {
            ok: true,
            ..Self::default()
        }
    }

    fn ok_str(s: String) -> Self {
        Self {
            ok: true,
            str: Some(s),
            ..Self::default()
        }
    }

    fn ok_opt_str(s: Option<String>) -> Self {
        Self {
            ok: true,
            str: s,
            ..Self::default()
        }
    }

    fn ok_num(n: f64) -> Self {
        Self {
            ok: true,
            num: Some(n),
            ..Self::default()
        }
    }

    fn ok_flag(b: bool) -> Self {
        Self {
            ok: true,
            flag: Some(b),
            ..Self::default()
        }
    }

    fn ok_node(id: Option<usize>) -> Self {
        Self {
            ok: true,
            node_id: id,
            ..Self::default()
        }
    }

    fn ok_nodes(ids: Vec<usize>) -> Self {
        Self {
            ok: true,
            node_ids: Some(ids),
            ..Self::default()
        }
    }

    fn err(msg: String) -> Self {
        Self {
            ok: false,
            error: Some(msg),
            ..Self::default()
        }
    }
}

pub(super) struct ActiveHostState {
    pub session_id: String,
    pub page_url: Option<String>,
    pub dom: DomTree,
    pub local_storage: HashMap<String, String>,
    pub cookies: HashMap<String, String>,
    pub scroll_x: f64,
    pub scroll_y: f64,
    pub console_logs: Vec<ConsoleLogRecord>,
    pub network_errors: Vec<WebNetworkError>,
    pub opened_tabs: Vec<WebViewTabState>,
    pub existing_tab_count: usize,
    pub allow_custom_host_apis: bool,
    pub js_hooks: WebSandboxJsHookRegistry,
    pub last_host_rpc_result: Option<serde_json::Value>,
    pub host_ops_used: usize,
    pub max_host_ops: usize,
}

thread_local! {
    static ACTIVE_HOST: RefCell<Option<ActiveHostState>> = const { RefCell::new(None) };
}

pub(super) struct SafeHostScope {
    armed: bool,
}

impl SafeHostScope {
    pub(super) fn install(state: ActiveHostState) -> Self {
        ACTIVE_HOST.with(|slot| {
            *slot.borrow_mut() = Some(state);
        });
        Self { armed: true }
    }

    pub(super) fn take(mut self) -> Option<ActiveHostState> {
        self.armed = false;
        ACTIVE_HOST.with(|slot| slot.borrow_mut().take())
    }
}

impl Drop for SafeHostScope {
    fn drop(&mut self) {
        if self.armed {
            ACTIVE_HOST.with(|slot| {
                drop(slot.borrow_mut().take());
            });
        }
    }
}

pub(super) fn host_dispatch_native(
    _this: &JsValue,
    args: &[JsValue],
    ctx: &mut Context,
) -> JsResult<JsValue> {
    let op_str = args
        .get_or_undefined(0)
        .to_string(ctx)?
        .to_std_string_escaped();
    let payload_str = args
        .get_or_undefined(1)
        .to_string(ctx)?
        .to_std_string_escaped();
    let payload: HostOpPayload = match serde_json::from_str(&payload_str) {
        Ok(p) => p,
        Err(err) => {
            return serialize_reply(&HostOpReply::err(format!("invalid host payload: {err}")));
        }
    };

    let reply = ACTIVE_HOST.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some(host) = guard.as_mut() else {
            return HostOpReply::err("DOM host state not attached".to_owned());
        };
        host.host_ops_used = host.host_ops_used.saturating_add(1);
        if host.host_ops_used > host.max_host_ops {
            return HostOpReply::err(format!(
                "HostOpLimitExceeded: DOM host operation budget ({}) exceeded",
                host.max_host_ops
            ));
        }
        handle_host_op(host, &op_str, &payload)
    });
    serialize_reply(&reply)
}

fn serialize_reply(reply: &HostOpReply) -> JsResult<JsValue> {
    let json = serde_json::to_string(reply).map_err(|err| {
        JsError::from(JsNativeError::error().with_message(format!("host json err: {err}")))
    })?;
    Ok(JsValue::from(JsString::from(json)))
}

fn handle_host_op(host: &mut ActiveHostState, op: &str, p: &HostOpPayload) -> HostOpReply {
    if let Some(reply) = handle_dom_tree_op(host, op, p) {
        return reply;
    }
    if let Some(reply) = handle_dom_content_and_attr_op(host, op, p) {
        return reply;
    }
    handle_window_and_rpc_op(host, op, p)
}

fn handle_dom_tree_op(
    host: &mut ActiveHostState,
    op: &str,
    p: &HostOpPayload,
) -> Option<HostOpReply> {
    let reply = match op {
        "get_title" => HostOpReply::ok_str(host.dom.title()),
        "set_title" => match host.dom.set_title(p.value.as_deref().unwrap_or("")) {
            Ok(()) => HostOpReply::ok_empty(),
            Err(err) => HostOpReply::err(err),
        },
        "get_body" => HostOpReply::ok_node(host.dom.body_id()),
        "get_doc_element" => HostOpReply::ok_node(Some(host.dom.document_element_id())),
        "get_by_id" => {
            HostOpReply::ok_node(host.dom.get_element_by_id(p.value.as_deref().unwrap_or("")))
        }
        "query_selector" => {
            let scope = if let Some(id) = p.node_id {
                id
            } else {
                DOCUMENT_ROOT_NODE_ID
            };
            HostOpReply::ok_node(
                host.dom
                    .query_selector(scope, p.selector.as_deref().unwrap_or("")),
            )
        }
        "query_selector_all" => {
            let scope = if let Some(id) = p.node_id {
                id
            } else {
                DOCUMENT_ROOT_NODE_ID
            };
            HostOpReply::ok_nodes(
                host.dom
                    .query_selector_all(scope, p.selector.as_deref().unwrap_or("")),
            )
        }
        "create_element" => match host.dom.create_element(p.value.as_deref().unwrap_or("div")) {
            Ok(nid) => HostOpReply::ok_node(Some(nid)),
            Err(err) => HostOpReply::err(err),
        },
        "create_text" => match host.dom.create_text_node(p.value.as_deref().unwrap_or("")) {
            Ok(nid) => HostOpReply::ok_node(Some(nid)),
            Err(err) => HostOpReply::err(err),
        },
        "append_child" => match (p.node_id, p.child_id) {
            (Some(parent), Some(child)) => match host.dom.append_child(parent, child) {
                Ok(()) => HostOpReply::ok_empty(),
                Err(err) => HostOpReply::err(err),
            },
            _ => HostOpReply::err("append_child requires node_id and child_id".to_owned()),
        },
        "remove_child" => match (p.node_id, p.child_id) {
            (Some(parent), Some(child)) => match host.dom.remove_child(parent, child) {
                Ok(()) => HostOpReply::ok_empty(),
                Err(err) => HostOpReply::err(err),
            },
            _ => HostOpReply::err("remove_child requires node_id and child_id".to_owned()),
        },
        "remove_node" => {
            if let Some(nid) = p.node_id {
                host.dom.remove_node(nid);
            }
            HostOpReply::ok_empty()
        }
        "get_parent" => HostOpReply::ok_node(
            p.node_id
                .and_then(|nid| host.dom.node(nid))
                .and_then(|n| n.parent),
        ),
        "get_children" => HostOpReply::ok_nodes(
            p.node_id
                .map_or_else(Vec::new, |nid| host.dom.element_children(nid)),
        ),
        "get_tag" => HostOpReply::ok_str(
            p.node_id
                .and_then(|nid| host.dom.node(nid))
                .and_then(|n| n.tag_name())
                .unwrap_or("")
                .to_owned(),
        ),
        _ => return None,
    };
    Some(reply)
}

fn handle_dom_content_and_attr_op(
    host: &mut ActiveHostState,
    op: &str,
    p: &HostOpPayload,
) -> Option<HostOpReply> {
    let reply = match op {
        "get_text" => HostOpReply::ok_str(
            p.node_id
                .map_or_else(String::new, |nid| host.dom.text_content(nid)),
        ),
        "set_text" => {
            let Some(nid) = p.node_id else {
                return Some(HostOpReply::err("set_text requires node_id".to_owned()));
            };
            match host
                .dom
                .set_text_content(nid, p.value.as_deref().unwrap_or(""))
            {
                Ok(()) => HostOpReply::ok_empty(),
                Err(err) => HostOpReply::err(err),
            }
        }
        "get_inner_html" => HostOpReply::ok_str(
            p.node_id
                .map_or_else(String::new, |nid| host.dom.inner_html(nid)),
        ),
        "set_inner_html" => {
            let Some(nid) = p.node_id else {
                return Some(HostOpReply::err(
                    "set_inner_html requires node_id".to_owned(),
                ));
            };
            match host
                .dom
                .set_inner_html(nid, p.value.as_deref().unwrap_or(""))
            {
                Ok(()) => HostOpReply::ok_empty(),
                Err(err) => HostOpReply::err(err),
            }
        }
        "get_value" => HostOpReply::ok_str(
            p.node_id
                .map_or_else(String::new, |nid| host.dom.get_value(nid)),
        ),
        "set_value" => {
            let Some(nid) = p.node_id else {
                return Some(HostOpReply::err("set_value requires node_id".to_owned()));
            };
            match host.dom.set_value(nid, p.value.as_deref().unwrap_or("")) {
                Ok(()) => HostOpReply::ok_empty(),
                Err(err) => HostOpReply::err(err),
            }
        }
        "get_attr" => HostOpReply::ok_opt_str(
            p.node_id
                .and_then(|nid| host.dom.get_attribute(nid, p.name.as_deref().unwrap_or(""))),
        ),
        "set_attr" => {
            let Some(nid) = p.node_id else {
                return Some(HostOpReply::err("set_attr requires node_id".to_owned()));
            };
            match host.dom.set_attribute(
                nid,
                p.name.as_deref().unwrap_or(""),
                p.value.as_deref().unwrap_or(""),
            ) {
                Ok(()) => HostOpReply::ok_empty(),
                Err(err) => HostOpReply::err(err),
            }
        }
        "remove_attr" => {
            if let Some(nid) = p.node_id {
                host.dom
                    .remove_attribute(nid, p.name.as_deref().unwrap_or(""));
            }
            HostOpReply::ok_empty()
        }
        "class_list" => {
            let Some(nid) = p.node_id else {
                return Some(HostOpReply::err("class_list requires node_id".to_owned()));
            };
            match host.dom.class_list_op(
                nid,
                p.sub_op.as_deref().unwrap_or("contains"),
                p.value.as_deref().unwrap_or(""),
            ) {
                Ok(flag) => HostOpReply::ok_flag(flag),
                Err(err) => HostOpReply::err(err),
            }
        }
        "get_style" => HostOpReply::ok_str(p.node_id.map_or_else(String::new, |nid| {
            host.dom
                .get_style_prop(nid, p.name.as_deref().unwrap_or(""))
        })),
        "set_style" => {
            let Some(nid) = p.node_id else {
                return Some(HostOpReply::err("set_style requires node_id".to_owned()));
            };
            match host.dom.set_style_prop(
                nid,
                p.name.as_deref().unwrap_or(""),
                p.value.as_deref().unwrap_or(""),
            ) {
                Ok(()) => HostOpReply::ok_empty(),
                Err(err) => HostOpReply::err(err),
            }
        }
        _ => return None,
    };
    Some(reply)
}

fn handle_window_and_rpc_op(
    host: &mut ActiveHostState,
    op: &str,
    p: &HostOpPayload,
) -> HostOpReply {
    match op {
        "get_cookie" => {
            let mut pairs: Vec<String> = host
                .cookies
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            pairs.sort();
            HostOpReply::ok_str(pairs.join("; "))
        }
        "set_cookie" => {
            let raw = p.value.as_deref().unwrap_or("");
            let first_pair = raw.split(';').next().unwrap_or("").trim();
            if let Some((ck, cv)) = first_pair.split_once('=') {
                host.cookies
                    .insert(ck.trim().to_owned(), cv.trim().to_owned());
            }
            HostOpReply::ok_empty()
        }
        "console_log" => {
            let level = p.name.as_deref().unwrap_or("log").to_owned();
            let message = neutralize_page_text(p.value.as_deref().unwrap_or(""));
            let base = match i64::try_from(host.console_logs.len()) {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!(error = %err, "host console_logs len overflowed i64");
                    i64::MAX
                }
            };
            let ts = base.saturating_add(1);
            host.console_logs.push(ConsoleLogRecord {
                level,
                message,
                timestamp_ms: ts,
            });
            HostOpReply::ok_empty()
        }
        "storage_get" => HostOpReply::ok_opt_str(
            host.local_storage
                .get(p.name.as_deref().unwrap_or(""))
                .cloned(),
        ),
        "storage_set" => {
            host.local_storage.insert(
                p.name.as_deref().unwrap_or("").to_owned(),
                p.value.as_deref().unwrap_or("").to_owned(),
            );
            HostOpReply::ok_empty()
        }
        "storage_remove" => {
            host.local_storage.remove(p.name.as_deref().unwrap_or(""));
            HostOpReply::ok_empty()
        }
        "storage_clear" => {
            host.local_storage.clear();
            HostOpReply::ok_empty()
        }
        "get_scroll_x" => HostOpReply::ok_num(host.scroll_x),
        "get_scroll_y" => HostOpReply::ok_num(host.scroll_y),
        "scroll_by" => {
            host.scroll_x += p.x.unwrap_or(0.0);
            host.scroll_y += p.y.unwrap_or(0.0);
            HostOpReply::ok_empty()
        }
        "scroll_to" => {
            host.scroll_x = p.x.unwrap_or(0.0);
            host.scroll_y = p.y.unwrap_or(0.0);
            HostOpReply::ok_empty()
        }
        "window_open" => {
            let next_idx = host
                .existing_tab_count
                .saturating_add(host.opened_tabs.len())
                .saturating_add(1);
            let tab_id = format!("tab-{next_idx}");
            host.opened_tabs.push(WebViewTabState {
                tab_id: tab_id.clone(),
                url: p.value.as_deref().unwrap_or("").to_owned(),
                title: String::new(),
                active: false,
                html_source: None,
                dom_snapshot: None,
            });
            HostOpReply::ok_str(tab_id)
        }
        "flm_host_invoke" => {
            let api_name = p.name.as_deref().unwrap_or("");
            let raw_args = p.value.as_deref().unwrap_or("{}");
            let args_val: serde_json::Value = match serde_json::from_str(raw_args) {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!(error = %err, "non-JSON args in flm_host_invoke; defaulting empty object");
                    serde_json::Value::Object(serde_json::Map::new())
                }
            };
            match host.js_hooks.invoke_with_policy(
                &host.session_id,
                api_name,
                &args_val,
                host.allow_custom_host_apis,
                true,
            ) {
                Ok(val) => {
                    host.last_host_rpc_result = Some(val.clone());
                    match serde_json::to_string(&val) {
                        Ok(s) => HostOpReply::ok_str(s),
                        Err(err) => HostOpReply::err(format!("RPC result serialize err: {err}")),
                    }
                }
                Err(err) => HostOpReply::err(err),
            }
        }
        "loopback_fetch" => handle_loopback_fetch_op(host, p),
        other => HostOpReply::err(format!("unknown DOM host op '{other}'")),
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(serde::Serialize)]
struct LoopbackFetchWireReply {
    status: u16,
    body: String,
}

#[cfg(target_arch = "wasm32")]
fn handle_loopback_fetch_op(host: &mut ActiveHostState, p: &HostOpPayload) -> HostOpReply {
    let method = p.method.as_deref().unwrap_or("GET");
    let raw_target = p.value.as_deref().unwrap_or("");
    let origin = host.page_url.as_deref().unwrap_or("about:blank");
    let body_len = p.body.as_deref().map_or(0, str::len);
    tracing::debug!(
        method,
        target = raw_target,
        origin,
        content_type = p.content_type.as_deref().unwrap_or(""),
        body_len,
        header_count = p.headers.len(),
        "rejected loopback fetch on wasm32"
    );
    let msg = format!(
        "PermissionDenied: loopback {method} fetch to '{raw_target}' is unavailable on wasm32"
    );
    host.network_errors.push(WebNetworkError {
        url: neutralize_page_text(raw_target),
        method: method.to_ascii_uppercase(),
        status: 0,
        error: Some(neutralize_page_text(&msg)),
    });
    HostOpReply::err(msg)
}

#[cfg(not(target_arch = "wasm32"))]
fn record_host_fetch_failure(
    host: &mut ActiveHostState,
    url: &str,
    method: &str,
    status: u16,
    error: Option<&str>,
) {
    host.network_errors.push(WebNetworkError {
        url: neutralize_page_text(url),
        method: neutralize_page_text(method).to_ascii_uppercase(),
        status,
        error: error.map(neutralize_page_text),
    });
}

#[cfg(not(target_arch = "wasm32"))]
fn handle_loopback_fetch_op(host: &mut ActiveHostState, p: &HostOpPayload) -> HostOpReply {
    use crate::tools::webview_server_security::{
        LoopbackHttpRequest, LoopbackUrlClassification, MAX_LOOPBACK_RESPONSE_BYTES,
        classify_strict_loopback_http_url, send_active_loopback_http,
    };

    let raw_target = p.value.as_deref().unwrap_or("").trim();
    if raw_target.is_empty() {
        return HostOpReply::err("fetch URL cannot be empty".to_owned());
    }
    let resolved_url = if raw_target.starts_with("http://") || raw_target.starts_with("https://") {
        raw_target.to_owned()
    } else if let Some(base) = host.page_url.as_deref() {
        match classify_strict_loopback_http_url(base) {
            Ok(LoopbackUrlClassification::Loopback(base_parsed)) => {
                let rel_path = if raw_target.starts_with('/') {
                    raw_target.to_owned()
                } else {
                    format!("/{}", raw_target.trim_start_matches("./"))
                };
                format!("http://{}{rel_path}", base_parsed.host_header)
            }
            Ok(LoopbackUrlClassification::External | LoopbackUrlClassification::NotHttp) => {
                return HostOpReply::err(format!(
                    "PermissionDenied: relative fetch '{raw_target}' requires an active loopback page origin"
                ));
            }
            Err(err) => {
                return HostOpReply::err(format!("invalid base page URL for fetch: {err}"));
            }
        }
    } else {
        return HostOpReply::err(format!(
            "PermissionDenied: relative fetch '{raw_target}' requires an active loopback page origin"
        ));
    };

    let parsed = match classify_strict_loopback_http_url(&resolved_url) {
        Ok(LoopbackUrlClassification::Loopback(p)) => p,
        Ok(LoopbackUrlClassification::External) => {
            let msg = format!(
                "PermissionDenied: fetch to external URL '{resolved_url}' is blocked in embedded WebView sandbox"
            );
            record_host_fetch_failure(
                host,
                raw_target,
                p.method.as_deref().unwrap_or("GET"),
                0,
                Some(&msg),
            );
            return HostOpReply::err(msg);
        }
        Ok(LoopbackUrlClassification::NotHttp) => {
            let msg = format!("invalid HTTP fetch URL '{resolved_url}'");
            record_host_fetch_failure(
                host,
                raw_target,
                p.method.as_deref().unwrap_or("GET"),
                0,
                Some(&msg),
            );
            return HostOpReply::err(msg);
        }
        Err(err) => {
            record_host_fetch_failure(
                host,
                raw_target,
                p.method.as_deref().unwrap_or("GET"),
                0,
                Some(&err),
            );
            return HostOpReply::err(err);
        }
    };

    let method = p.method.as_deref().unwrap_or("GET");
    let body_bytes = p.body.as_deref().map(str::as_bytes);
    match send_active_loopback_http(&LoopbackHttpRequest {
        method,
        parsed: &parsed,
        original_url: &resolved_url,
        content_type: p.content_type.as_deref(),
        extra_headers: &p.headers,
        body: body_bytes,
        max_bytes: MAX_LOOPBACK_RESPONSE_BYTES,
    }) {
        Ok((status, body)) => {
            if !(200..300).contains(&status) {
                record_host_fetch_failure(host, raw_target, method, status, None);
            }
            let reply = LoopbackFetchWireReply { status, body };
            match serde_json::to_string(&reply) {
                Ok(json) => HostOpReply::ok_str(json),
                Err(err) => HostOpReply::err(format!("fetch reply serialize err: {err}")),
            }
        }
        Err(err) => {
            record_host_fetch_failure(host, raw_target, method, 0, Some(&err));
            HostOpReply::err(err)
        }
    }
}
