// verification-level: V5
//! Integration tests for L136.A.1 (User-Configurable Web Sandbox Backends) and
//! L136.B.1 (Platform-Independent Custom JavaScript Host API Hooks).
#![cfg(test)]

use std::{
    collections::BTreeMap,
    io::{Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
};

use flm_agent::{
    tool::Tool,
    tools::{
        webview::{WebViewInspectTool, WebViewSession, WebViewSessionRegistry},
        webview_backend::{
            LocalWorkspaceWebServer, PlaywrightBrowserBackend, WebSandboxBackendKind,
            WebSandboxBackendPreference, WebSandboxBackendRegistry, WebSandboxConfig,
            WebSandboxHostApiHandler, WebSandboxJsHookRegistry, WebSandboxJsHookSpec,
            WebSandboxSecurityPolicy,
        },
    },
};
use serde_json::{Value, json};

#[derive(Debug)]
struct EchoHostHandler;

impl WebSandboxHostApiHandler for EchoHostHandler {
    fn invoke(&self, session_id: &str, api_name: &str, args: &Value) -> Result<Value, String> {
        Ok(json!({
            "session_id": session_id,
            "api": api_name,
            "echo": args,
        }))
    }
}

#[derive(Debug)]
struct KvStoreHostHandler {
    entries: Mutex<BTreeMap<String, String>>,
}

impl KvStoreHostHandler {
    fn new(initial: &[(&str, &str)]) -> Self {
        let mut map = BTreeMap::new();
        for (k, v) in initial {
            map.insert((*k).to_owned(), (*v).to_owned());
        }
        Self {
            entries: Mutex::new(map),
        }
    }
}

impl WebSandboxHostApiHandler for KvStoreHostHandler {
    fn invoke(&self, _session_id: &str, api_name: &str, args: &Value) -> Result<Value, String> {
        match api_name {
            "kv.get" => {
                let key = args
                    .get("key")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing 'key' string argument".to_owned())?
                    .to_owned();
                let val = {
                    let guard = self
                        .entries
                        .lock()
                        .map_err(|e| format!("Mutex poisoned: {e}"))?;
                    guard.get(&key).cloned()
                };
                Ok(json!({
                    "key": key,
                    "value": val,
                }))
            }
            "kv.set" => {
                let key = args
                    .get("key")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing 'key' string argument".to_owned())?
                    .to_owned();
                let value = args
                    .get("value")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing 'value' string argument".to_owned())?
                    .to_owned();
                {
                    let mut guard = self
                        .entries
                        .lock()
                        .map_err(|e| format!("Mutex poisoned: {e}"))?;
                    guard.insert(key.clone(), value.clone());
                }
                Ok(json!({
                    "updated": true,
                    "key": key,
                    "value": value,
                }))
            }
            other => Err(format!("Unsupported API: {other}")),
        }
    }
}

fn send_raw_http_request(port: u16, raw_request: &str) -> std::io::Result<String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.write_all(raw_request.as_bytes())?;
    stream.flush()?;
    let mut response = String::new();
    stream.read_to_string(&mut response)?;
    Ok(response)
}

#[test]
fn test_web_sandbox_backend_selection_with_user_config() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let html_path = temp.path().join("index.html");
    std::fs::write(
        &html_path,
        "<!DOCTYPE html><html><head><title>Sandbox Config Test</title></head><body><button id=\"go\">Go</button></body></html>",
    )
    .expect("write index.html");

    // 1. Explicit EmbeddedDomEngine selection via WebSandboxConfig
    let embedded_cfg = WebSandboxConfig::new()
        .with_backend_mode(WebSandboxBackendPreference::EmbeddedDomEngine)
        .with_custom_init_scripts(vec!["window.__bootstrapped = 'yes';".to_owned()])
        .with_allow_custom_host_apis(true);

    let backend = WebSandboxBackendRegistry::select_with_config(&embedded_cfg);
    assert_eq!(backend.kind(), WebSandboxBackendKind::EmbeddedDomEngine);

    let mut session = WebViewSession::new("cfg-session");
    let policy = WebSandboxSecurityPolicy::recommended_balanced();
    let snap = backend
        .navigate(&mut session, "index.html", Some(temp.path()), &policy)
        .expect("navigate index.html in EmbeddedDomEngine");
    assert_eq!(snap.title, "Sandbox Config Test");

    // 2. Explicit PlaywrightBrowserBackend configuration with custom CDP endpoint
    let playwright_cfg = WebSandboxConfig::new()
        .with_backend_mode(WebSandboxBackendPreference::PlaywrightHeadless)
        .with_cdp_endpoint("ws://127.0.0.1:9222/devtools/browser/test")
        .with_custom_init_scripts(vec!["console.log('init');".to_owned()]);
    let pw_backend = PlaywrightBrowserBackend::from_config(&playwright_cfg);
    assert_eq!(
        pw_backend.cdp_endpoint(),
        Some("ws://127.0.0.1:9222/devtools/browser/test")
    );

    let selected_pw = WebSandboxBackendRegistry::select_with_config(&playwright_cfg);
    assert_eq!(
        selected_pw.kind(),
        WebSandboxBackendKind::PlaywrightHeadless
    );

    // 3. Explicit NativePlatformWebView and WebIframeSrcDoc preferences
    let native_cfg = WebSandboxConfig::new()
        .with_backend_mode(WebSandboxBackendPreference::NativePlatformWebView);
    let native_backend = WebSandboxBackendRegistry::select_with_config(&native_cfg);
    assert_eq!(
        native_backend.kind(),
        WebSandboxBackendKind::NativePlatformWebView
    );

    let iframe_cfg =
        WebSandboxConfig::new().with_backend_mode(WebSandboxBackendPreference::WebIframeSrcDoc);
    let iframe_backend = WebSandboxBackendRegistry::select_with_config(&iframe_cfg);
    assert_eq!(
        iframe_backend.kind(),
        WebSandboxBackendKind::WebIframeSrcDoc
    );
}

#[test]
fn test_custom_js_hooks_across_embedded_dom_and_local_http_rpc_server() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let html_path = temp.path().join("index.html");
    std::fs::write(
        &html_path,
        "<!DOCTYPE html><html><head><title>JS Hooks Sandbox</title></head><body><div id=\"out\">ready</div></body></html>",
    )
    .expect("write index.html");

    let hooks = WebSandboxJsHookRegistry::new();
    let echo_handler: Arc<dyn WebSandboxHostApiHandler> = Arc::new(EchoHostHandler);
    hooks.register_handler(
        WebSandboxJsHookSpec::new("workspace.Echo", "Echoes payload back to guest JS")
            .with_js_wrapper(
                "window.echoHost = (msg) => window.flmHost.invoke('workspace.Echo', { msg });",
            ),
        echo_handler,
    );

    let kv_handler: Arc<dyn WebSandboxHostApiHandler> =
        Arc::new(KvStoreHostHandler::new(&[("theme", "solarized")]));
    hooks.register_handler(
        WebSandboxJsHookSpec::new("kv.get", "Read key from host KV store").with_js_wrapper(
            "window.myKv = { get: (key) => window.flmHost.invoke('kv.get', { key }) };",
        ),
        Arc::clone(&kv_handler),
    );
    hooks.register_handler(
        WebSandboxJsHookSpec::new("kv.set", "Write key to host KV store"),
        kv_handler,
    );

    let bootstrap_js = hooks.render_bootstrap_js();
    assert!(bootstrap_js.contains("window.echoHost ="));
    assert!(bootstrap_js.contains("window.myKv ="));

    // A. Test direct invocation inside EmbeddedDomEngine
    let cfg = WebSandboxConfig::new()
        .with_backend_mode(WebSandboxBackendPreference::EmbeddedDomEngine)
        .with_allow_custom_host_apis(true);
    let backend = WebSandboxBackendRegistry::select_with_config_and_hooks(&cfg, hooks.clone());
    let mut session = WebViewSession::new("hook-session");
    let policy = cfg.to_security_policy();
    let snap = backend
        .navigate(&mut session, "index.html", Some(temp.path()), &policy)
        .expect("navigate index.html");
    assert_eq!(snap.title, "JS Hooks Sandbox");

    let eval_echo = backend
        .evaluate_js(
            &mut session,
            r#"await window.flmHost.invoke("workspace.Echo", {"greeting": "hello-rust"})"#,
            &policy,
        )
        .expect("evaluate window.flmHost.invoke");
    let parsed_echo: Value = serde_json::from_str(&eval_echo).expect("valid JSON from echo");
    assert_eq!(parsed_echo["api"], "workspace.Echo");
    assert_eq!(parsed_echo["echo"]["greeting"], "hello-rust");

    // Test custom wrapper function call in EmbeddedDomEngine (`window.myKv.get('theme')`)
    let eval_wrapper = backend
        .evaluate_js(&mut session, "window.myKv.get('theme')", &policy)
        .expect("evaluate custom wrapper window.myKv.get");
    let parsed_kv: Value = serde_json::from_str(&eval_wrapper).expect("valid JSON from kv.get");
    assert_eq!(parsed_kv["key"], "theme");
    assert_eq!(parsed_kv["value"], "solarized");

    // Mutate KV via window.flmHost.invoke("kv.set", ...) and read window.flmHost.lastResult
    let eval_set = backend
        .evaluate_js(
            &mut session,
            r#"window.flmHost.invoke("kv.set", {"key": "theme", "value": "dracula"})"#,
            &policy,
        )
        .expect("evaluate kv.set");
    let parsed_set: Value = serde_json::from_str(&eval_set).expect("valid JSON from kv.set");
    assert_eq!(parsed_set["updated"], true);

    let last_res = backend
        .evaluate_js(&mut session, "window.flmHost.lastResult", &policy)
        .expect("evaluate window.flmHost.lastResult");
    let parsed_last: Value = serde_json::from_str(&last_res).expect("valid JSON from lastResult");
    assert_eq!(parsed_last["value"], "dracula");

    // B. Test LocalWorkspaceWebServer HTTP serving + POST /__flm_rpc (Playwright / Browser transport)
    let server = LocalWorkspaceWebServer::start_with_hooks(temp.path(), hooks.clone(), true)
        .expect("start LocalWorkspaceWebServer with hooks");

    let get_html_req = format!(
        "GET /index.html HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        server.port()
    );
    let html_resp =
        send_raw_http_request(server.port(), &get_html_req).expect("GET /index.html succeeds");
    assert!(html_resp.starts_with("HTTP/1.1 200 OK"));
    assert!(html_resp.contains("id=\"flm-observer-shim\""));
    assert!(html_resp.contains("id=\"flm-custom-js-hooks\""));
    assert!(html_resp.contains("window.myKv ="));

    let rpc_body = r#"{"rpc_id":99,"api":"kv.get","args":{"key":"theme"}}"#;
    let csrf_tok = server.js_hooks().csrf_token();
    let post_rpc_req = format!(
        "POST /__flm_rpc HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Flm-Csrf-Token: {csrf_tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        server.port(),
        rpc_body.len(),
        rpc_body
    );
    let rpc_resp =
        send_raw_http_request(server.port(), &post_rpc_req).expect("POST /__flm_rpc succeeds");
    assert!(
        rpc_resp.starts_with("HTTP/1.1 200 OK"),
        "Expected 200 OK from /__flm_rpc, got: {rpc_resp}"
    );
    let body_split = rpc_resp
        .split("\r\n\r\n")
        .nth(1)
        .expect("HTTP response body");
    let rpc_json: Value = serde_json::from_str(body_split).expect("parse /__flm_rpc JSON");
    assert_eq!(rpc_json["key"], "theme");
    assert_eq!(rpc_json["value"], "dracula");

    // Verify 403 Forbidden when allow_custom_host_apis is false
    let locked_server = LocalWorkspaceWebServer::start_with_hooks(temp.path(), hooks, false)
        .expect("start locked LocalWorkspaceWebServer");
    let locked_csrf = locked_server.js_hooks().csrf_token();
    let forbidden_req = format!(
        "POST /__flm_rpc HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Flm-Csrf-Token: {locked_csrf}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        locked_server.port(),
        rpc_body.len(),
        rpc_body
    );
    let forbidden_resp = send_raw_http_request(locked_server.port(), &forbidden_req)
        .expect("send request to locked server");
    assert!(
        forbidden_resp.starts_with("HTTP/1.1 403 Forbidden"),
        "Expected 403 Forbidden when allow_custom_host_apis=false, got: {forbidden_resp}"
    );
}

#[tokio::test]
async fn test_webview_inspect_tool_register_and_call_host_api_actions() {
    let temp = tempfile::tempdir().expect("create tempdir");
    std::fs::write(
        temp.path().join("app.html"),
        "<!DOCTYPE html><html><head><title>Tool Host API</title></head><body><h1>App</h1></body></html>",
    )
    .expect("write app.html");

    let cfg = WebSandboxConfig::new()
        .with_backend_mode(WebSandboxBackendPreference::EmbeddedDomEngine)
        .with_allow_custom_host_apis(true);
    let hooks = WebSandboxJsHookRegistry::new();
    let tool = WebViewInspectTool::with_registry(WebViewSessionRegistry::new())
        .with_workspace_root(temp.path())
        .with_sandbox_config(cfg)
        .with_js_hooks(hooks);

    // 1. Navigate to app.html with explicit backend_mode override
    let open_args = json!({
        "action": "navigate",
        "url": "app.html",
        "backend_mode": "embedded_dom_engine"
    });
    let open_out = tool
        .execute(&open_args)
        .await
        .expect("navigate should succeed");
    assert_eq!(open_out["title"], "Tool Host API");
    assert_eq!(open_out["backend_kind"], "embedded_dom_engine");

    // 2. Register a custom JS hook via register_js_hook action
    let reg_args = json!({
        "action": "register_js_hook",
        "api_name": "agent.Ping",
        "text": "Returns pong with caller arguments",
        "js_wrapper_script": "window.pingHost = (tag) => window.flmHost.invoke('agent.Ping', { tag });"
    });
    let reg_out = tool
        .execute(&reg_args)
        .await
        .expect("register_js_hook should succeed");
    assert_eq!(reg_out["status"], "registered");
    assert_eq!(reg_out["api_name"], "agent.Ping");

    // 3. Call the registered host API directly via call_host_api action
    let call_args = json!({
        "action": "call_host_api",
        "api_name": "agent.Ping",
        "api_args": { "tag": "direct-call" }
    });
    let call_out = tool
        .execute(&call_args)
        .await
        .expect("call_host_api should succeed");
    assert_eq!(call_out["status"], "ok");
    assert_eq!(call_out["result"]["api"], "agent.Ping");
    assert_eq!(call_out["result"]["args"]["tag"], "direct-call");

    // 4. Evaluate guest JS calling window.pingHost('from-wrapper')
    let eval_args = json!({
        "action": "evaluate",
        "script": "window.pingHost('from-wrapper')"
    });
    let eval_out = tool
        .execute(&eval_args)
        .await
        .expect("evaluate window.pingHost should succeed");
    assert_eq!(eval_out["status"], "evaluated");
    let eval_res_str = eval_out["result"].as_str().expect("result string");
    let eval_res_json: Value = serde_json::from_str(eval_res_str).expect("parse result JSON");
    assert_eq!(eval_res_json["api"], "agent.Ping");
    assert_eq!(eval_res_json["args"]["tag"], "from-wrapper");
}

#[test]
fn test_l188f_local_workspace_server_skips_observer_shim_for_raw_http_clients() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let raw_html =
        "<!DOCTYPE html><html><head><title>Hi</title></head><body><h1>OK</h1></body></html>";
    std::fs::write(temp.path().join("index.html"), raw_html).expect("write index.html");

    let hooks = WebSandboxJsHookRegistry::new();
    let server = LocalWorkspaceWebServer::start_with_hooks(temp.path(), hooks.clone(), true)
        .expect("start LocalWorkspaceWebServer");

    // 1. Raw programmatic HTTP clients (`http_fetch` / `web_fetch`, `curl`, `Python-urllib`)
    //    must receive clean HTML without the ~4.8 KB `<script id="flm-observer-shim">`.
    for ua in [
        flm_agent::tools::http::client::AGENT_USER_AGENT,
        "curl/8.7.1",
        "Python-urllib/3.12",
    ] {
        let req = format!(
            "GET /index.html HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nUser-Agent: {ua}\r\nAccept: */*\r\nConnection: close\r\n\r\n",
            server.port()
        );
        let resp = send_raw_http_request(server.port(), &req).expect("raw HTTP fetch succeeds");
        assert!(
            resp.starts_with("HTTP/1.1 200 OK"),
            "expected 200 OK for UA {ua}, got: {resp}"
        );
        let body = resp.split("\r\n\r\n").nth(1).expect("HTTP response body");
        assert!(
            !body.contains("id=\"flm-observer-shim\""),
            "raw HTTP client ({ua}) must NOT receive flm-observer-shim: len={}",
            body.len()
        );
        assert!(
            !body.contains("id=\"flm-custom-js-hooks\""),
            "raw HTTP client ({ua}) must NOT receive flm-custom-js-hooks"
        );
        assert_eq!(body.trim(), raw_html);
        assert!(
            body.len() < 256,
            "clean HTML payload should remain compact (~{} B), got {} B",
            raw_html.len(),
            body.len()
        );
    }

    // 2. Real browser / OS WebView navigation (`Mozilla/5.0` + `Sec-Fetch-Dest: document`)
    //    MUST still receive the observer shim and custom JS hook bootstrap.
    let browser_req = format!(
        "GET /index.html HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nUser-Agent: Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15\r\nSec-Fetch-Dest: document\r\nConnection: close\r\n\r\n",
        server.port()
    );
    let browser_resp =
        send_raw_http_request(server.port(), &browser_req).expect("browser fetch succeeds");
    assert!(browser_resp.starts_with("HTTP/1.1 200 OK"));
    assert!(browser_resp.contains("id=\"flm-observer-shim\""));
    assert!(browser_resp.contains("id=\"flm-custom-js-hooks\""));

    // 3. Explicit opt-in header overrides raw UA; explicit opt-out overrides browser UA.
    let force_shim_req = format!(
        "GET /index.html HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nUser-Agent: curl/8.7.1\r\nX-Flm-Observer-Shim: 1\r\nConnection: close\r\n\r\n",
        server.port()
    );
    let force_shim_resp =
        send_raw_http_request(server.port(), &force_shim_req).expect("opt-in fetch succeeds");
    assert!(force_shim_resp.contains("id=\"flm-observer-shim\""));

    let force_raw_req = format!(
        "GET /index.html HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nUser-Agent: Mozilla/5.0\r\nSec-Fetch-Dest: document\r\nX-Flm-Observer-Shim: 0\r\nConnection: close\r\n\r\n",
        server.port()
    );
    let force_raw_resp =
        send_raw_http_request(server.port(), &force_raw_req).expect("opt-out fetch succeeds");
    assert!(!force_raw_resp.contains("id=\"flm-observer-shim\""));

    // 4. Verify raw TCP handler (`handle_workspace_http_connection`, used on iOS) also skips shim
    //    for raw `ferrislm-agent/*` requests and injects for browser requests.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind raw test listener");
    let raw_port = listener.local_addr().expect("local addr").port();
    let ws_root = temp.path().to_path_buf();
    let hooks_clone = hooks;
    let handle = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept client");
            flm_agent::tools::webview_server::handle_workspace_http_connection(
                &mut stream,
                &ws_root,
                &hooks_clone,
                true,
            );
        }
    });
    let raw_tcp_agent_req = format!(
        "GET /index.html HTTP/1.1\r\nHost: 127.0.0.1:{raw_port}\r\nUser-Agent: {}\r\nConnection: close\r\n\r\n",
        flm_agent::tools::http::client::AGENT_USER_AGENT
    );
    let raw_tcp_agent_resp =
        send_raw_http_request(raw_port, &raw_tcp_agent_req).expect("raw TCP agent fetch");
    let raw_tcp_body = raw_tcp_agent_resp
        .split("\r\n\r\n")
        .nth(1)
        .expect("raw TCP body");
    assert!(!raw_tcp_body.contains("id=\"flm-observer-shim\""));
    assert_eq!(raw_tcp_body.trim(), raw_html);

    let raw_tcp_browser_req = format!(
        "GET /index.html HTTP/1.1\r\nHost: 127.0.0.1:{raw_port}\r\nUser-Agent: Mozilla/5.0 AppleWebKit/605.1.15\r\nSec-Fetch-Dest: document\r\nConnection: close\r\n\r\n"
    );
    let raw_tcp_browser_resp =
        send_raw_http_request(raw_port, &raw_tcp_browser_req).expect("raw TCP browser fetch");
    assert!(raw_tcp_browser_resp.contains("id=\"flm-observer-shim\""));
    handle.join().expect("raw TCP server thread joined");
}
