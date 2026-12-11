#![forbid(unsafe_code)]
//! Virtual sandboxed `requests` library compatibility bridge for embedded Python scripts.
//!
//! Intercepts standard Python idioms like `import requests`, `requests.get`, and `requests.post`,
//! routing network I/O through the host's [`crate::tools::http::HttpRequestTool`] or
//! [`crate::tools::http::WebFetchTool`] with full SSRF guardrails, permission checks,
//! and network taint propagation.

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use monty_types::{ExtFunctionResult, MontyException, MontyObject};

use crate::{
    tool::{Tool, ToolError},
    tools::{
        http::{TOOL_NAME_HTTP_REQUEST, TOOL_NAME_WEB_FETCH},
        python_bridge::{execute_bridged_python_tool_call, json_to_monty, monty_to_json},
    },
    types::ToolName,
};

static RESP_COUNTER: AtomicU64 = AtomicU64::new(1);

const SCHEME_DELIMITER: &str = "://";
const LOCALHOST_PREFIX: &str = "localhost:";
const IPV6_LOOPBACK_PREFIX: &str = "[::1]:";
const LOOPBACK_PREFIX: &str = "127.0.0.1:";
const AUTHORITY_DELIMITERS: [char; 4] = ['/', '?', '#', '\\'];

#[derive(serde::Serialize)]
struct BridgedHttpBodyWire<T> {
    kind: &'static str,
    value: T,
}

#[derive(serde::Serialize)]
struct UrlOnlyWireArgs<'a> {
    url: &'a str,
}

#[derive(serde::Serialize)]
struct VirtualRequestsAuthWireArgs<'a> {
    url: &'a str,
    method: &'a str,
}

/// Checks if a function name belongs to the virtual `requests` HTTP bridge.
#[must_use]
pub fn is_virtual_requests_call(func_name: &str) -> bool {
    matches!(
        func_name,
        "__virtual_requests_get"
            | "__virtual_requests_post"
            | "__virtual_requests_put"
            | "__virtual_requests_delete"
            | "__virtual_requests_patch"
            | "__virtual_requests_head"
            | "__virtual_requests_options"
            | "__virtual_requests_request"
    )
}

const REQUESTS_MODULE_SHIM_DEF: &str = "class __FlmRequestsModule:
    def get(self, url, **kwargs):
        return __virtual_requests_get(url, **kwargs)
    def post(self, url, **kwargs):
        return __virtual_requests_post(url, **kwargs)
    def put(self, url, **kwargs):
        return __virtual_requests_put(url, **kwargs)
    def delete(self, url, **kwargs):
        return __virtual_requests_delete(url, **kwargs)
    def patch(self, url, **kwargs):
        return __virtual_requests_patch(url, **kwargs)
    def head(self, url, **kwargs):
        return __virtual_requests_head(url, **kwargs)
    def options(self, url, **kwargs):
        return __virtual_requests_options(url, **kwargs)
    def request(self, method, url, **kwargs):
        return __virtual_requests_request(method, url, **kwargs)
";

/// Checks if a function name is a generated `.json` callback for an in-flight response.
#[must_use]
pub fn is_virtual_response_json_call(func_name: &str) -> bool {
    func_name.starts_with("__resp_json_")
}

/// Rewrites `import requests` and `requests.<method>(...)` into virtual calls.
///
/// Also binds a module instance for dynamic `getattr(requests, ...)` access.
#[must_use]
pub fn rewrite_requests_imports_and_calls(code: &str) -> String {
    let mut lines = Vec::new();
    let mut module_aliases = vec!["requests".to_owned()];
    let mut bound_aliases: Vec<(String, String)> = Vec::new();
    let mut imported_verbs: Vec<String> = Vec::new();

    for line in code.lines() {
        let trimmed = line.trim();
        if trimmed == "import requests" {
            let indent_len = line.len().saturating_sub(line.trim_start().len());
            let indent = line[..indent_len].to_owned();
            bound_aliases.push((indent.clone(), "requests".to_owned()));
            lines.push(format!("{indent}requests = __FlmRequestsModule()"));
        } else if let Some(alias) = trimmed.strip_prefix("import requests as ") {
            let indent_len = line.len().saturating_sub(line.trim_start().len());
            let indent = line[..indent_len].to_owned();
            let clean_alias = alias.trim();
            if clean_alias.is_empty() {
                lines.push(format!("{indent}pass"));
            } else {
                module_aliases.push(clean_alias.to_owned());
                bound_aliases.push((indent.clone(), clean_alias.to_owned()));
                lines.push(format!("{indent}{clean_alias} = __FlmRequestsModule()"));
            }
        } else if let Some(imported) = trimmed.strip_prefix("from requests import ") {
            let indent_len = line.len().saturating_sub(line.trim_start().len());
            let indent = &line[..indent_len];
            for item in imported.split(',').map(str::trim) {
                if matches!(
                    item,
                    "get" | "post" | "put" | "delete" | "patch" | "head" | "options" | "request"
                ) {
                    imported_verbs.push(item.to_owned());
                }
            }
            lines.push(format!("{indent}pass"));
        } else {
            lines.push(line.to_owned());
        }
    }
    let joined = lines.join("\n");
    let with_shim = if !bound_aliases.is_empty() && !joined.contains("class __FlmRequestsModule:") {
        crate::tools::python_bridge::insert_python_preamble_after_header(
            &joined,
            REQUESTS_MODULE_SHIM_DEF,
        )
    } else {
        joined
    };

    let mut replacements = Vec::new();
    for mod_name in &module_aliases {
        for verb in [
            "get", "post", "put", "delete", "patch", "head", "options", "request",
        ] {
            replacements.push((
                format!("{mod_name}.{verb}"),
                format!("__virtual_requests_{verb}"),
            ));
        }
    }
    for verb in &imported_verbs {
        replacements.push((format!("{verb}("), format!("__virtual_requests_{verb}(")));
    }

    crate::tools::python_bridge::rewrite_tokens_outside_strings_and_comments(
        &with_shim,
        &replacements,
    )
}

/// Pair of tool lookup maps `(tools, http_tools)` used by virtual `requests` calls.
pub type VirtualRequestsToolMaps<'a, S1, S2> = (
    &'a HashMap<ToolName, Arc<dyn Tool>, S1>,
    &'a HashMap<ToolName, Arc<dyn Tool>, S2>,
);

fn extract_authority(raw_url: &str) -> Option<String> {
    let trimmed = raw_url.trim();
    let rest = match trimmed.split_once(SCHEME_DELIMITER) {
        Some((_, r)) => r,
        None => trimmed,
    };
    let authority_end = rest.find(AUTHORITY_DELIMITERS).unwrap_or(rest.len());
    let auth = rest[..authority_end].trim().to_ascii_lowercase();
    if auth.is_empty() {
        None
    } else if let Some(rest_port) = auth.strip_prefix(LOCALHOST_PREFIX) {
        Some(format!("{LOOPBACK_PREFIX}{rest_port}"))
    } else if let Some(rest_port) = auth.strip_prefix(IPV6_LOOPBACK_PREFIX) {
        Some(format!("{LOOPBACK_PREFIX}{rest_port}"))
    } else {
        Some(auth)
    }
}

fn matches_allowed_base_authority(url: &str, allowed_base_url: Option<&str>) -> bool {
    let Some(target_auth) = extract_authority(url) else {
        return false;
    };
    if !target_auth.starts_with(LOOPBACK_PREFIX) {
        return false;
    }
    let Some(base) = allowed_base_url else {
        return false;
    };
    let Some(base_auth) = extract_authority(base) else {
        return false;
    };
    target_auth == base_auth
}

/// Checks if `url` targets an exempted local loopback server (`127.0.0.1:<port>`).
///
/// Exempts `allowed_base_url` (`L106.J.2`) and active sandboxed workspace servers registered in
/// `WebViewSessionRegistry`.
#[must_use]
pub fn is_exempt_embedded_loopback_url(url: &str, allowed_base_url: Option<&str>) -> bool {
    let Some(target_auth) = extract_authority(url) else {
        return false;
    };
    if !target_auth.starts_with(LOOPBACK_PREFIX) {
        return false;
    }
    #[cfg(feature = "tool-webview")]
    if crate::tools::WebViewSessionRegistry::shared().has_active_server_on_authority(&target_auth) {
        return true;
    }
    matches_allowed_base_authority(url, allowed_base_url)
}

fn extract_raw_requests_url<'a>(
    func_name: &str,
    args: &'a [MontyObject],
    kwargs: &'a [(MontyObject, MontyObject)],
) -> Option<&'a str> {
    let url_arg = if func_name == "__virtual_requests_request" {
        args.get(1)
    } else {
        args.first()
    };
    url_arg.and_then(|u| u.as_ref().as_str()).or_else(|| {
        kwargs.iter().find_map(|(k, v)| {
            if k.as_ref().as_str() == Some("url") {
                v.as_ref().as_str()
            } else {
                None
            }
        })
    })
}

fn resolve_virtual_requests_method(
    func_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
) -> &'static str {
    match func_name {
        "__virtual_requests_post" => "POST",
        "__virtual_requests_put" => "PUT",
        "__virtual_requests_delete" => "DELETE",
        "__virtual_requests_patch" => "PATCH",
        "__virtual_requests_head" => "HEAD",
        "__virtual_requests_options" => "OPTIONS",
        "__virtual_requests_request" => {
            let method_str = args.first().and_then(|m| m.as_ref().as_str()).or_else(|| {
                kwargs.iter().find_map(|(k, v)| {
                    if k.as_ref().as_str() == Some("method") {
                        v.as_ref().as_str()
                    } else {
                        None
                    }
                })
            });
            match method_str.map(|s| s.trim().to_ascii_uppercase()).as_deref() {
                Some("POST") => "POST",
                Some("PUT") => "PUT",
                Some("DELETE") => "DELETE",
                Some("PATCH") => "PATCH",
                Some("HEAD") => "HEAD",
                Some("OPTIONS") => "OPTIONS",
                _ => "GET",
            }
        }
        _ => "GET",
    }
}

/// Checks whether a virtual `requests` invocation targets an exempted local loopback endpoint
/// (`allowed_base_url` or an active workspace `HTTPServer` registered in `WebViewSessionRegistry`).
#[must_use]
pub fn is_virtual_requests_call_exempt_loopback(
    func_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    allowed_base_url: Option<&str>,
) -> bool {
    extract_raw_requests_url(func_name, args, kwargs)
        .is_some_and(|u| is_exempt_embedded_loopback_url(u, allowed_base_url))
}

/// Returns `true` when a virtual `requests` call uses a mutating HTTP method (`POST`, `PUT`, `PATCH`, `DELETE`).
#[must_use]
pub fn is_mutating_virtual_requests_call(func_name: &str, args: &[MontyObject]) -> bool {
    is_mutating_virtual_requests_call_with_kwargs(func_name, args, &[])
}

/// Returns `true` when a virtual `requests` call (inspecting both positional `args` and `kwargs["method"]`)
/// uses a mutating HTTP method (`POST`, `PUT`, `PATCH`, `DELETE`).
#[must_use]
pub fn is_mutating_virtual_requests_call_with_kwargs(
    func_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
) -> bool {
    matches!(
        resolve_virtual_requests_method(func_name, args, kwargs),
        "POST" | "PUT" | "PATCH" | "DELETE"
    )
}

/// Builds a strongly-typed JSON object (`{"url": ..., "method": ...}`) for policy authorization (`SEC-10`).
#[must_use]
pub(crate) fn build_virtual_requests_auth_args_json(
    func_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
) -> serde_json::Value {
    let url = extract_raw_requests_url(func_name, args, kwargs).unwrap_or("");
    let method = resolve_virtual_requests_method(func_name, args, kwargs);
    serde_json::to_value(VirtualRequestsAuthWireArgs { url, method }).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing VirtualRequestsAuthWireArgs");
        serde_json::Value::Object(serde_json::Map::new())
    })
}

struct ParsedRequestsPayload {
    method: &'static str,
    url: String,
    headers_map: serde_json::Map<String, serde_json::Value>,
    body_val: Option<serde_json::Value>,
    is_exempt_loopback: bool,
}

fn parse_virtual_requests_payload(
    func_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    embedded_loopback: Option<(Option<&str>, Option<&str>)>,
) -> Result<ParsedRequestsPayload, ToolError> {
    let method = resolve_virtual_requests_method(func_name, args, kwargs);
    let mut url = extract_raw_requests_url(func_name, args, kwargs)
        .map(str::to_owned)
        .ok_or_else(|| ToolError::InvalidArgs {
            name: ToolName::new(TOOL_NAME_HTTP_REQUEST),
            reason: "requests call missing required 'url' parameter".to_owned(),
        })?;

    for (k, v) in kwargs {
        if k.as_ref().as_str() == Some("params")
            && let Some(pairs) = v.as_ref().pairs()
        {
            let mut query_parts = Vec::new();
            for (qk, qv) in pairs {
                let k_str = qk.as_str().map_or_else(|| qk.to_string(), str::to_owned);
                let v_str = qv.as_str().map_or_else(|| qv.to_string(), str::to_owned);
                query_parts.push(format!("{k_str}={v_str}"));
            }
            if !query_parts.is_empty() {
                let joiner = if url.contains('?') { "&" } else { "?" };
                url.push_str(joiner);
                url.push_str(&query_parts.join("&"));
            }
        }
    }

    let mut headers_map = serde_json::Map::new();
    for (k, v) in kwargs {
        if k.as_ref().as_str() == Some("headers")
            && let Some(pairs) = v.as_ref().pairs()
        {
            for (hk, hv) in pairs {
                let k_str = hk.as_str().map_or_else(|| hk.to_string(), str::to_owned);
                let v_str = hv.as_str().map_or_else(|| hv.to_string(), str::to_owned);
                headers_map.insert(k_str, serde_json::Value::String(v_str));
            }
        }
    }

    let mut body_val: Option<serde_json::Value> = None;
    for (k, v) in kwargs {
        if k.as_ref().as_str() == Some("json") {
            let json_body = monty_to_json(v);
            headers_map
                .entry("Content-Type".to_owned())
                .or_insert_with(|| serde_json::Value::String("application/json".to_owned()));
            body_val = Some(json_body);
            break;
        } else if k.as_ref().as_str() == Some("data") {
            let text_body = match monty_types::unstable::root_node(v) {
                monty_types::unstable::MontyNode::String(s) => s.clone(),
                monty_types::unstable::MontyNode::Bytes(b) => {
                    String::from_utf8_lossy(b).into_owned()
                }
                _ => v.to_string(),
            };
            body_val = Some(serde_json::Value::String(text_body));
            break;
        }
    }

    let (allowed_base_url, ephemeral_token) = embedded_loopback.unwrap_or((None, None));
    let is_exempt_loopback = is_exempt_embedded_loopback_url(&url, allowed_base_url);
    let is_allowed_base = matches_allowed_base_authority(&url, allowed_base_url);
    if is_exempt_loopback {
        if is_allowed_base
            && let Some(tok) = ephemeral_token
            && !headers_map.contains_key("Authorization")
            && !headers_map.contains_key("authorization")
        {
            headers_map.insert(
                "Authorization".to_owned(),
                serde_json::Value::String(format!("Bearer {tok}")),
            );
        }
        if !headers_map.contains_key("Origin")
            && !headers_map.contains_key("origin")
            && let Some((scheme, rest)) = url.split_once(SCHEME_DELIMITER)
        {
            let auth = rest.split(AUTHORITY_DELIMITERS).next().unwrap_or(rest);
            headers_map.insert(
                "Origin".to_owned(),
                serde_json::Value::String(format!("{scheme}://{auth}")),
            );
        }
    }

    Ok(ParsedRequestsPayload {
        method,
        url,
        headers_map,
        body_val,
        is_exempt_loopback,
    })
}

/// Policy tuple `(enable_requests, embedded_loopback_origin_and_token)` for virtual `requests`.
pub type VirtualRequestsPolicy<'a> = (bool, Option<(Option<&'a str>, Option<&'a str>)>);

/// Executes a virtual `requests` HTTP call by routing through `http_request` or `web_fetch`.
///
/// # Errors
/// Returns [`ToolError`] if arguments are invalid or execution fails.
pub async fn execute_virtual_requests_call<
    S1: std::hash::BuildHasher + Sync,
    S2: std::hash::BuildHasher + Sync,
>(
    func_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    tool_maps: VirtualRequestsToolMaps<'_, S1, S2>,
    async_runtime: Option<&(crate::inbox::AsyncToolRuntime, String)>,
    max_wait_budget: Duration,
    requests_policy: VirtualRequestsPolicy<'_>,
) -> Result<
    (
        serde_json::Value,
        MontyObject,
        Option<(String, MontyObject)>,
    ),
    ToolError,
> {
    let (tools, http_tools) = tool_maps;
    let (enable_requests, embedded_loopback) = requests_policy;
    if !enable_requests {
        return Err(ToolError::PermissionDenied {
            name: ToolName::new(TOOL_NAME_HTTP_REQUEST),
            permission: crate::Permission::Network,
            reason: "Python virtual 'requests' library is disabled by [tools].python_enable_requests = false".to_owned(),
        });
    }
    let ParsedRequestsPayload {
        method,
        url,
        headers_map,
        body_val,
        is_exempt_loopback,
    } = parse_virtual_requests_payload(func_name, args, kwargs, embedded_loopback)?;

    let http_tool_opt = tools
        .get(&ToolName::new(TOOL_NAME_HTTP_REQUEST))
        .or_else(|| http_tools.get(&ToolName::new(TOOL_NAME_HTTP_REQUEST)))
        .or_else(|| tools.get(&ToolName::new(TOOL_NAME_WEB_FETCH)))
        .or_else(|| http_tools.get(&ToolName::new(TOOL_NAME_WEB_FETCH)));

    let effective_http_tool: Arc<dyn Tool> = if is_exempt_loopback {
        let mut loopback_tool = crate::tools::http::HttpRequestTool::new()
            .with_allow_loopback(true)
            .with_forbid_cross_authority_redirects(true);
        if let Some(existing) = http_tool_opt
            && let Some(existing_req) = existing
                .as_any()
                .and_then(|a| a.downcast_ref::<crate::tools::http::HttpRequestTool>())
        {
            loopback_tool = loopback_tool.with_allowlist(existing_req.allowlist().clone());
            if let Some(vault) = existing_req.surrogate_vault() {
                loopback_tool = loopback_tool.with_surrogate_vault(vault.clone());
            }
            if existing_req.has_custom_transport()
                && let Some(tr) = existing_req.transport()
            {
                loopback_tool = loopback_tool.with_transport(Arc::clone(tr));
            }
        }
        Arc::new(loopback_tool)
    } else if let Some(t) = http_tool_opt {
        Arc::clone(t)
    } else {
        return Err(ToolError::PermissionDenied {
            name: ToolName::new(TOOL_NAME_HTTP_REQUEST),
            permission: crate::Permission::Network,
            reason: "Python virtual 'requests' requires 'http_request' or 'web_fetch' to be registered and enabled".to_owned(),
        });
    };
    let http_tool = &effective_http_tool;

    let (cleaned_args, result) = if http_tool.name().as_str() == TOOL_NAME_HTTP_REQUEST {
        let mut request_args = serde_json::Map::new();
        request_args.insert("url".to_owned(), serde_json::Value::String(url.clone()));
        request_args.insert(
            "method".to_owned(),
            serde_json::Value::String(method.to_owned()),
        );
        if !headers_map.is_empty() {
            request_args.insert(
                "headers".to_owned(),
                serde_json::Value::Object(headers_map.clone()),
            );
        }
        if let Some(b) = body_val {
            let structured_body = match b {
                serde_json::Value::String(s) => serde_json::to_value(BridgedHttpBodyWire {
                    kind: "text",
                    value: s,
                }),
                other => serde_json::to_value(BridgedHttpBodyWire {
                    kind: "json",
                    value: other,
                }),
            }
            .map_err(|err| ToolError::Internal {
                name: ToolName::new(TOOL_NAME_HTTP_REQUEST),
                message: format!("failed serializing bridged HTTP request body: {err}"),
            })?;
            request_args.insert("body".to_owned(), structured_body);
        }
        request_args.insert(
            "response_format".to_owned(),
            serde_json::Value::String("raw_text".to_owned()),
        );
        let raw_args = serde_json::Value::Object(request_args);
        execute_bridged_python_tool_call(http_tool, &raw_args, async_runtime, max_wait_budget)
            .await?
    } else {
        let raw_args = serde_json::to_value(UrlOnlyWireArgs { url: &url }).map_err(|err| {
            ToolError::Internal {
                name: ToolName::new(TOOL_NAME_WEB_FETCH),
                message: format!("failed serializing bridged URL arguments: {err}"),
            }
        })?;
        execute_bridged_python_tool_call(http_tool, &raw_args, async_runtime, max_wait_budget)
            .await?
    };

    let status_code = result
        .get("status")
        .and_then(serde_json::Value::as_i64)
        .or_else(|| {
            result
                .get("status_code")
                .and_then(serde_json::Value::as_i64)
        })
        .unwrap_or(200);

    let body_text = result
        .get("text_body")
        .and_then(serde_json::Value::as_str)
        .or_else(|| result.get("body").and_then(serde_json::Value::as_str))
        .or_else(|| result.get("text").and_then(serde_json::Value::as_str))
        .or_else(|| result.get("content").and_then(serde_json::Value::as_str))
        .unwrap_or("");

    let headers_obj = result
        .get("headers")
        .cloned()
        .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));

    let parsed_json = match serde_json::from_str::<serde_json::Value>(body_text) {
        Ok(v) => Some(v),
        Err(err) => {
            tracing::trace!(error = %err, "Response body is not valid JSON");
            None
        }
    };
    let resp_seq = RESP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let json_fn_name = format!("__resp_json_{resp_seq}");

    let parsed_monty_obj = parsed_json.as_ref().map(json_to_monty);
    let monty_resp = build_response_namedtuple(
        status_code,
        &url,
        &headers_obj,
        body_text,
        parsed_monty_obj.as_ref(),
        &json_fn_name,
    );

    let json_callback = parsed_monty_obj.map(|obj| (json_fn_name, obj));
    Ok((cleaned_args, monty_resp, json_callback))
}

fn build_response_namedtuple(
    status_code: i64,
    url: &str,
    headers_val: &serde_json::Value,
    body_text: &str,
    parsed_json: Option<&MontyObject>,
    json_fn_name: &str,
) -> MontyObject {
    let ok_bool = (200..400).contains(&status_code);
    let mut pairs = Vec::new();
    if let serde_json::Value::Object(map) = headers_val {
        for (k, v) in map {
            pairs.push((
                MontyObject::string(k.clone()),
                MontyObject::string(v.as_str().unwrap_or("")),
            ));
        }
    }

    MontyObject::named_tuple(
        "Response",
        [
            "status_code",
            "ok",
            "text",
            "content",
            "headers",
            "url",
            "json",
            "data",
        ],
        [
            MontyObject::int(status_code),
            MontyObject::bool(ok_bool),
            MontyObject::string(body_text),
            MontyObject::bytes(body_text.as_bytes()),
            MontyObject::dict(pairs),
            MontyObject::string(url),
            MontyObject::function(json_fn_name, Some("Parse response body as JSON".to_owned())),
            parsed_json.cloned().unwrap_or_else(MontyObject::none),
        ],
    )
}

/// Handles a `.json` method invocation on a virtual response object.
#[must_use]
pub fn handle_response_json_call(cached: Option<&MontyObject>) -> ExtFunctionResult {
    match cached {
        Some(obj) => ExtFunctionResult::Return(obj.clone()),
        None => ExtFunctionResult::Error(MontyException::new(
            monty_types::ExcType::ValueError,
            Some("No JSON object could be decoded from response body".to_owned()),
        )),
    }
}
