// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests verifying that a small model can author a modern web app (TypeScript + SCSS + HTML),
//! compile and serve it via the embedded sandboxed Python `http.server`, and inspect/automate it
//! with the `webview_inspect` tool.

use flm_agent::{
    Tool,
    tools::{
        FsSandbox, PythonTool, WebViewInspectTool, WebViewSessionRegistry,
        python_stdlib::execute_sandboxed_http_server_stop,
    },
    workspace_context::{SharedWorkspaceContext, WorkspaceContext},
};

const TEST_SESSION_ID: &str = "test-small-model-session";
const HTTP_OK_STATUS: i64 = 200;
const DEFAULT_TURN_NUM: i64 = 0;

#[tokio::test]
async fn test_small_model_python_http_server_serves_compiled_web_app() {
    let temp = tempfile::tempdir().expect("create temp workspace");
    let root = temp.path();

    // 1. Small model authors modern web app files: SCSS styles, TypeScript logic, and HTML structure
    let scss_content = r"$primary-color: #2563eb;
$bg-color: #f8fafc;

.container {
    background-color: $bg-color;
    padding: 16px;
    .counter-btn {
        color: $primary-color;
        font-weight: 600;
        &:hover {
            opacity: 0.85;
        }
    }
}
";
    std::fs::write(root.join("styles.scss"), scss_content).expect("write styles.scss");

    let app_ts_content = r#"interface CounterState {
    count: number;
    label: string;
}

const state: CounterState = { count: 0, label: "Clicks" };

function increment(): void {
    state.count += 1;
    const el = document.getElementById("count-display");
    if (el) {
        el.textContent = `${state.label}: ${state.count}`;
    }
}
"#;
    std::fs::write(root.join("app.ts"), app_ts_content).expect("write app.ts");

    let html_content = r#"<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Small Model Smart Counter</title>
    <link rel="stylesheet" href="styles.css">
    <style lang="scss">
        $badge-bg: #10b981;
        .badge { background-color: $badge-bg; padding: 4px 8px; border-radius: 4px; color: #ffffff; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Smart App</h1>
        <span class="badge">v1.0</span>
        <button id="counter-btn" class="counter-btn" onclick="increment()">
            <span id="count-display">Clicks: 0</span>
        </button>
    </div>
    <script src="app.js"></script>
    <script lang="ts">
        const appVersion: number = 42;
        console.log("Embedded TypeScript loaded, version: " + appVersion);
    </script>
</body>
</html>
"#;
    std::fs::write(root.join("index.html"), html_content).expect("write index.html");

    // 2. Run Python script in the sandbox starting the sandboxed `http.server`
    let ws_ctx = WorkspaceContext::new(root).expect("create workspace context");
    let shared_ws = SharedWorkspaceContext::new(ws_ctx);
    let sandbox = FsSandbox::new(root)
        .expect("create sandbox")
        .with_workspace_context(shared_ws.clone());
    let py_tool = PythonTool::new()
        .with_workspace_context(shared_ws)
        .with_sandbox(&sandbox);

    let script = r##"from http.server import HTTPServer, SimpleHTTPRequestHandler
import requests

server = HTTPServer(('127.0.0.1', 0), SimpleHTTPRequestHandler)
url = server.url
base_url = server.base_url

resp_html = requests.get(url)
resp_css = requests.get(base_url + "/styles.css")
resp_js = requests.get(base_url + "/app.js")

server.server_close()

{
    "url": url,
    "base_url": base_url,
    "html_status": resp_html.status_code,
    "css_status": resp_css.status_code,
    "js_status": resp_js.status_code,
    "html_text": resp_html.text,
    "html_has_compiled_scss": "#10b981" in resp_html.text,
    "html_has_lowered_ts": "appVersion" in resp_html.text and ": number" not in resp_html.text,
    "css_has_primary": "#2563eb" in resp_css.text,
    "js_has_lowered_interface": "state = {" in resp_js.text and "interface CounterState" not in resp_js.text,
}
"##;

    let args = serde_json::json!({ "code": script });
    let result = py_tool
        .execute(&args)
        .await
        .expect("python execution must succeed");

    let res_obj = result
        .get("result")
        .expect("result dict must be returned by python tool");

    assert_eq!(res_obj["html_status"], HTTP_OK_STATUS);
    assert_eq!(res_obj["css_status"], HTTP_OK_STATUS);
    assert_eq!(res_obj["js_status"], HTTP_OK_STATUS);
    assert_eq!(res_obj["html_has_compiled_scss"], true);
    assert_eq!(res_obj["html_has_lowered_ts"], true);
    assert_eq!(res_obj["css_has_primary"], true);
    assert_eq!(res_obj["js_has_lowered_interface"], true);
}

#[tokio::test]
async fn test_small_model_authors_and_automates_web_app_in_webview() {
    let temp = tempfile::tempdir().expect("create temp workspace");
    let root = temp.path();

    let html_content = r#"<!DOCTYPE html>
<html>
<head>
    <title>Interactive Todo & Counter</title>
</head>
<body>
    <h1>Task Board</h1>
    <button id="counter-btn">Count: <span id="counter-val">0</span></button>
    <div id="todo-section">
        <input id="new-task-input" type="text" value="" placeholder="Enter task name" />
        <button id="add-task-btn">Add Task</button>
        <ul id="task-list"></ul>
    </div>
</body>
</html>
"#;
    std::fs::write(root.join("index.html"), html_content).expect("write index.html");

    let session_registry = WebViewSessionRegistry::new();
    let webview_tool =
        WebViewInspectTool::with_registry(session_registry).with_workspace_root(root.to_path_buf());

    // 1. Mount the HTML page in WebViewInspectTool
    let mounted = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "load_html",
            "session_id": TEST_SESSION_ID,
            "html": html_content,
        }))
        .expect("load_html should succeed");
    assert_eq!(mounted["title"], "Interactive Todo & Counter");

    // 2. Query DOM state and verify accessibility references [e1], [e2], [e3]
    let dom = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "get_dom_state",
            "session_id": TEST_SESSION_ID,
        }))
        .expect("get_dom_state should succeed");

    let elements = dom["interactive_elements"]
        .as_array()
        .expect("interactive elements array");
    assert!(
        elements.len() >= 3,
        "expected at least 3 interactive elements"
    );

    let btn_counter = elements
        .iter()
        .find(|el| el["id"] == "counter-btn")
        .expect("counter button element");
    assert_eq!(btn_counter["is_interactive"], true);
    let counter_ref_id = btn_counter["ref_id"].as_str().expect("ref_id");

    let input_task = elements
        .iter()
        .find(|el| el["id"] == "new-task-input")
        .expect("task input element");
    let input_ref_id = input_task["ref_id"].as_str().expect("input ref_id");

    let btn_add = elements
        .iter()
        .find(|el| el["id"] == "add-task-btn")
        .expect("add task button element");
    let add_ref_id = btn_add["ref_id"].as_str().expect("add ref_id");

    // 3. Automate interaction: click counter button by ref_id
    let click_res = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "click",
            "session_id": TEST_SESSION_ID,
            "selector": format!("[{counter_ref_id}]"),
        }))
        .expect("click counter button");
    assert_eq!(click_res["element_found"], true);

    // 4. Automate interaction: input task name by ref_id
    let input_res = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "input",
            "session_id": TEST_SESSION_ID,
            "selector": format!("[{input_ref_id}]"),
            "text": "Ship autonomous web app",
        }))
        .expect("input task name");
    assert_eq!(input_res["element_found"], true);
    assert_eq!(input_res["value_set"], "Ship autonomous web app");

    // 5. Automate interaction: click add task button by ref_id
    let add_res = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "click",
            "session_id": TEST_SESSION_ID,
            "selector": format!("[{add_ref_id}]"),
        }))
        .expect("click add task button");
    assert_eq!(add_res["element_found"], true);

    // 6. Evaluate script to inspect live DOM state
    let eval_res = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "evaluate",
            "session_id": TEST_SESSION_ID,
            "script": "document.title = 'Verified Automated Web App'; document.title",
        }))
        .expect("evaluate script");
    assert_eq!(eval_res["result"], "Verified Automated Web App");
}

#[tokio::test]
async fn test_python_http_server_interoperability_with_webview_inspect() {
    let temp = tempfile::tempdir().expect("create temp workspace");
    let root = temp.path();

    let html_content = r#"<!DOCTYPE html>
<html>
<head>
    <title>Full Sandbox Pipeline</title>
</head>
<body>
    <div id="content">Pipeline Initialized</div>
</body>
</html>
"#;
    std::fs::write(root.join("index.html"), html_content).expect("write index.html");

    // 1. Python script starts http.server and returns URL
    let ws_ctx = WorkspaceContext::new(root).expect("create workspace context");
    let shared_ws = SharedWorkspaceContext::new(ws_ctx);
    let sandbox = FsSandbox::new(root)
        .expect("create sandbox")
        .with_workspace_context(shared_ws.clone());
    let py_tool = PythonTool::new()
        .with_workspace_context(shared_ws)
        .with_sandbox(&sandbox);

    let script = r#"from http.server import HTTPServer, SimpleHTTPRequestHandler

server = HTTPServer(('127.0.0.1', 0), SimpleHTTPRequestHandler)
{
    "url": server.url,
    "base_url": server.base_url,
    "port": server.server_port,
    "server_id": server._server_id,
}
"#;

    let args = serde_json::json!({ "code": script });
    let py_result = py_tool.execute(&args).await.expect("start python server");

    let server_info = py_result
        .get("result")
        .expect("server info dict must be returned");
    let server_url = server_info["url"].as_str().expect("server url");
    let server_id = server_info["server_id"].as_str().expect("server_id");
    assert!(server_url.starts_with("http://127.0.0.1:"));

    // 2. WebViewInspectTool inspects the live page served by the Python server
    let webview_tool = WebViewInspectTool::new().with_workspace_root(root.to_path_buf());
    let nav_res = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "navigate",
            "session_id": "py-pipeline-session",
            "url": server_url,
        }))
        .expect("navigate to python server url");

    assert_eq!(nav_res["title"], "Full Sandbox Pipeline");
    assert!(
        nav_res["visible_text_summary"]
            .as_str()
            .unwrap()
            .contains("Pipeline Initialized")
    );

    // 3. Clean up the Python server
    let stop_args = vec![monty_types::MontyObject::string(server_id)];
    let stop_res = execute_sandboxed_http_server_stop(&stop_args);
    assert!(stop_res.is_ok());
}

#[tokio::test]
async fn test_small_model_multiturn_web_app_workflow_and_rpc() {
    let temp = tempfile::tempdir().expect("create temp workspace");
    let root = temp.path();

    // Register custom host RPC handler in WebSandboxJsHookRegistry
    let hook_registry = flm_agent::tools::WebSandboxJsHookRegistry::shared();
    hook_registry.register_fn(
        flm_agent::tools::WebSandboxJsHookSpec::new(
            "ping_backend",
            "Host RPC endpoint for autonomous testing",
        ),
        |_session_id, _api, args| {
            let turn_val = args
                .get("turn")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(DEFAULT_TURN_NUM);
            Ok(serde_json::json!({
                "pong": true,
                "turn": turn_val,
                "status": "online",
            }))
        },
    );

    // Turn 1: Small model creates multi-component web app with nested assets
    let assets_dir = root.join("assets");
    std::fs::create_dir_all(&assets_dir).expect("create assets dir");

    let scss_content = r"$theme-primary: #3b82f6;
$theme-bg: #0f172a;

.app-card {
    background-color: $theme-bg;
    color: #f8fafc;
    border: 2px solid $theme-primary;
    padding: 16px;
    border-radius: 8px;
}
";
    std::fs::write(assets_dir.join("theme.scss"), scss_content).expect("write theme.scss");

    let ts_content = r"interface AppState {
    votes: number;
    title: string;
}

const appState: AppState = { votes: 0, title: 'MultiTurn Demo' };

function castVote(): void {
    appState.votes += 1;
    const btn = document.getElementById('vote-btn');
    if (btn) {
        btn.textContent = `Votes: ${appState.votes}`;
    }
}
";
    std::fs::write(assets_dir.join("main.ts"), ts_content).expect("write main.ts");

    let html_content = r#"<!DOCTYPE html>
<html>
<head>
    <title>MultiTurn Web Studio</title>
    <link rel="stylesheet" href="assets/theme.css">
</head>
<body>
    <div class="app-card">
        <h1>MultiTurn Autonomous Workspace</h1>
        <input id="prompt-input" type="text" placeholder="Enter task prompt" />
        <button id="submit-btn" onclick="submitPrompt()">Submit Task</button>
        <p id="output-panel">Status: Idle</p>
        <button id="vote-btn" onclick="castVote()">Votes: 0</button>
    </div>
    <script src="assets/main.js"></script>
    <script>
    function submitPrompt() {
        var input = document.getElementById('prompt-input');
        var out = document.getElementById('output-panel');
        if (input && out) {
            out.textContent = 'Processed: ' + input.value;
        }
    }
    </script>
</body>
</html>
"#;
    std::fs::write(root.join("index.html"), html_content).expect("write index.html");

    // Turn 2: Run Python script starting http.server and verifying compiled endpoints + RPC
    let ws_ctx = WorkspaceContext::new(root).expect("create workspace context");
    let shared_ws = SharedWorkspaceContext::new(ws_ctx);
    let sandbox = FsSandbox::new(root)
        .expect("create sandbox")
        .with_workspace_context(shared_ws.clone());
    let py_tool = PythonTool::new()
        .with_workspace_context(shared_ws)
        .with_sandbox(&sandbox);

    let py_script = r##"from http.server import HTTPServer, SimpleHTTPRequestHandler
import requests

server = HTTPServer(('127.0.0.1', 0), SimpleHTTPRequestHandler)
url = server.url
base_url = server.base_url

resp_html = requests.get(url)
resp_css = requests.get(base_url + "/assets/theme.css")
resp_js = requests.get(base_url + "/assets/main.js")
resp_rpc = requests.post(base_url + "/__flm_rpc", json={"api": "ping_backend", "args": {"turn": 2}})

{
    "server_id": server._server_id,
    "url": url,
    "base_url": base_url,
    "html_ok": resp_html.status_code == 200,
    "css_ok": resp_css.status_code == 200,
    "js_ok": resp_js.status_code == 200,
    "rpc_ok": resp_rpc.status_code == 200,
    "css_has_theme": "#0f172a" in resp_css.text,
    "js_lowered": "appState = {" in resp_js.text and "interface AppState" not in resp_js.text,
    "rpc_pong": "pong" in resp_rpc.text and '"turn":2' in resp_rpc.text.replace(" ", ""),
}
"##;

    let py_res = py_tool
        .execute(&serde_json::json!({ "code": py_script }))
        .await
        .expect("run turn 2 python server");
    let server_data = py_res["result"].as_object().expect("python result object");
    assert_eq!(server_data["html_ok"], true);
    assert_eq!(server_data["css_ok"], true);
    assert_eq!(server_data["js_ok"], true);
    assert_eq!(server_data["rpc_ok"], true);
    assert_eq!(server_data["css_has_theme"], true);
    assert_eq!(server_data["js_lowered"], true);
    assert_eq!(server_data["rpc_pong"], true);

    let server_id = server_data["server_id"].as_str().expect("server id");
    let server_url = server_data["url"].as_str().expect("server url");

    // Turn 3: WebViewInspectTool navigates to live app and queries accessibility elements
    let session_id = "multiturn-studio-session";
    let webview_tool = WebViewInspectTool::new().with_workspace_root(root.to_path_buf());

    let nav_res = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "navigate",
            "session_id": session_id,
            "url": server_url,
        }))
        .expect("navigate to live web app");
    assert_eq!(nav_res["title"], "MultiTurn Web Studio");

    let dom = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "get_dom_state",
            "session_id": session_id,
        }))
        .expect("get dom state");

    let elements = dom["interactive_elements"]
        .as_array()
        .expect("interactive elements array");
    let prompt_input = elements
        .iter()
        .find(|el| el["id"] == "prompt-input")
        .expect("prompt input");
    let submit_btn = elements
        .iter()
        .find(|el| el["id"] == "submit-btn")
        .expect("submit button");
    let vote_btn = elements
        .iter()
        .find(|el| el["id"] == "vote-btn")
        .expect("vote button");

    let input_ref = prompt_input["ref_id"].as_str().expect("input ref");
    let submit_ref = submit_btn["ref_id"].as_str().expect("submit ref");
    let vote_ref = vote_btn["ref_id"].as_str().expect("vote ref");

    // Turn 4: Automate multi-step user actions across the app
    let input_action = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "input",
            "session_id": session_id,
            "selector": format!("[{input_ref}]"),
            "text": "Refactor edge inference scheduler",
        }))
        .expect("input text");
    assert_eq!(input_action["element_found"], true);

    let click_submit = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "click",
            "session_id": session_id,
            "selector": format!("[{submit_ref}]"),
        }))
        .expect("click submit");
    assert_eq!(click_submit["element_found"], true);

    let click_vote = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "click",
            "session_id": session_id,
            "selector": format!("[{vote_ref}]"),
        }))
        .expect("click vote");
    assert_eq!(click_vote["element_found"], true);

    // Turn 5: Evaluate live page state changes
    let eval_res = webview_tool
        .execute_sync(&serde_json::json!({
            "action": "evaluate",
            "session_id": session_id,
            "script": "document.getElementById('prompt-input').value",
        }))
        .expect("eval input value");
    assert_eq!(eval_res["result"], "Refactor edge inference scheduler");

    // Clean up python server
    let stop_args = vec![monty_types::MontyObject::string(server_id)];
    let stop_res = execute_sandboxed_http_server_stop(&stop_args);
    assert!(stop_res.is_ok());
}

#[tokio::test]
async fn test_small_model_python_http_server_star_import_and_static_assets() {
    let temp = tempfile::tempdir().expect("create temp workspace");
    let root = temp.path();

    // Small model generates web app with diverse static assets:
    // JSON configuration, text readme, SVG icon, and WebAssembly dummy header
    let manifest_json = r#"{"name": "edge-agent-app", "version": "1.0.0", "active": true}"#;
    std::fs::write(root.join("app_manifest.json"), manifest_json).expect("write manifest");

    let readme_txt = "Autonomous Small Model Web Studio\nOffline first.\n";
    std::fs::write(root.join("info.txt"), readme_txt).expect("write txt");

    let wasm_bytes = b"\0asm\x01\0\0\0";
    std::fs::write(root.join("engine.wasm"), wasm_bytes).expect("write wasm");

    let html_content = r#"<!DOCTYPE html>
<html>
<head>
    <title>Static Asset Studio</title>
</head>
<body>
    <h1 id="title">Static Asset Demo</h1>
    <div id="status">Loading</div>
    <button id="toggle-btn" onclick="toggleStatus()">Toggle</button>
    <script>
    function toggleStatus() {
        var el = document.getElementById("status");
        if (el) {
            el.textContent = "Status: Active";
        }
    }
    </script>
</body>
</html>
"#;
    std::fs::write(root.join("index.html"), html_content).expect("write index.html");

    let ws_ctx = WorkspaceContext::new(root).expect("create workspace context");
    let shared_ws = SharedWorkspaceContext::new(ws_ctx);
    let sandbox = FsSandbox::new(root)
        .expect("create sandbox")
        .with_workspace_context(shared_ws.clone());
    let py_tool = PythonTool::new()
        .with_workspace_context(shared_ws)
        .with_sandbox(&sandbox);

    // Verify small model can write `from http.server import *` and fetch diverse assets
    let script = r#"from http.server import *
import requests

server = HTTPServer(('127.0.0.1', 0), SimpleHTTPRequestHandler)
base = server.base_url

resp_json = requests.get(base + "/app_manifest.json")
resp_txt = requests.get(base + "/info.txt")
resp_wasm = requests.get(base + "/engine.wasm")

server.server_close()

{
    "server_id": server._server_id,
    "json_status": resp_json.status_code,
    "txt_status": resp_txt.status_code,
    "wasm_status": resp_wasm.status_code,
    "json_content_type": resp_json.headers.get("content-type", ""),
    "txt_content_type": resp_txt.headers.get("content-type", ""),
    "wasm_content_type": resp_wasm.headers.get("content-type", ""),
    "json_name": resp_json.json().get("name", "") if resp_json.status_code == 200 else "",
    "txt_body": resp_txt.text,
    "wasm_len": len(resp_wasm.content),
}
"#;

    let args = serde_json::json!({ "code": script });
    let py_result = py_tool
        .execute(&args)
        .await
        .expect("execute python script with star import");
    let result_obj = py_result
        .get("result")
        .expect("python result object must exist");

    assert_eq!(result_obj["json_status"], HTTP_OK_STATUS);
    assert_eq!(result_obj["txt_status"], HTTP_OK_STATUS);
    assert_eq!(result_obj["wasm_status"], HTTP_OK_STATUS);

    let json_ct = result_obj["json_content_type"].as_str().unwrap_or("");
    let txt_ct = result_obj["txt_content_type"].as_str().unwrap_or("");
    let wasm_ct = result_obj["wasm_content_type"].as_str().unwrap_or("");

    assert!(json_ct.contains("application/json"));
    assert!(txt_ct.contains("text/plain"));
    assert!(wasm_ct.contains("application/wasm"));

    assert_eq!(result_obj["json_name"], "edge-agent-app");
    assert!(
        result_obj["txt_body"]
            .as_str()
            .unwrap_or("")
            .contains("Autonomous Small Model Web Studio")
    );
    assert_eq!(result_obj["wasm_len"], 8);
}

#[tokio::test]
async fn test_small_model_python_http_server_context_manager() {
    let temp = tempfile::tempdir().expect("create temp workspace");
    let root = temp.path();

    let html_content = "<!DOCTYPE html><html><body><h1>Context Manager Test</h1></body></html>";
    std::fs::write(root.join("index.html"), html_content).expect("write index.html");

    let ws_ctx = WorkspaceContext::new(root).expect("create workspace context");
    let shared_ws = SharedWorkspaceContext::new(ws_ctx);
    let sandbox = FsSandbox::new(root)
        .expect("create sandbox")
        .with_workspace_context(shared_ws.clone());
    let py_tool = PythonTool::new()
        .with_workspace_context(shared_ws)
        .with_sandbox(&sandbox);

    // Verify `with HTTPServer(...) as server:` context manager pattern commonly written by LLMs
    let script = r#"from http.server import HTTPServer, SimpleHTTPRequestHandler
import requests

with HTTPServer(('127.0.0.1', 0), SimpleHTTPRequestHandler) as server:
    url = server.url
    resp = requests.get(url)
    status_inside = resp.status_code
    server_id = server._server_id
    serving_inside = server.is_serving

# Outside with block, server is closed
{
    "status_inside": status_inside,
    "serving_inside": serving_inside,
    "serving_outside": server.is_serving,
    "server_id": server_id,
}
"#;

    let args = serde_json::json!({ "code": script });
    let py_result = py_tool
        .execute(&args)
        .await
        .expect("execute python script with context manager");
    let result_obj = py_result
        .get("result")
        .expect("python result object must exist");

    assert_eq!(result_obj["status_inside"], HTTP_OK_STATUS);
    assert_eq!(result_obj["serving_inside"], true);
    assert_eq!(result_obj["serving_outside"], false);
}

#[tokio::test]
async fn test_is_exempt_embedded_loopback_url_and_active_registry() {
    use flm_agent::tools::python_requests::is_exempt_embedded_loopback_url;

    let base_allowed = "http://127.0.0.1:8080";
    assert!(is_exempt_embedded_loopback_url(
        "http://127.0.0.1:8080/api/status",
        Some(base_allowed)
    ));
    assert!(is_exempt_embedded_loopback_url(
        "http://localhost:8080/api/status",
        Some(base_allowed)
    ));
    assert!(!is_exempt_embedded_loopback_url(
        "http://127.0.0.1:9090/api/status",
        Some(base_allowed)
    ));
    assert!(!is_exempt_embedded_loopback_url(
        "https://external-service.org/data",
        Some(base_allowed)
    ));
    assert!(!is_exempt_embedded_loopback_url(
        "http://192.168.1.50:8080/internal",
        Some(base_allowed)
    ));

    // Test active server registry dynamic lookup
    let temp = tempfile::tempdir().expect("create workspace");
    let registry = WebViewSessionRegistry::shared();
    let session_id = "test_active_authority";
    let server = registry
        .start_session_server(
            session_id,
            temp.path().to_path_buf(),
            flm_agent::tools::WebSandboxJsHookRegistry::new(),
            false,
            None,
        )
        .expect("start session server");
    let actual_port = server.port();

    let dynamic_authority = format!("127.0.0.1:{actual_port}");
    assert!(registry.has_active_server_on_authority(&dynamic_authority));

    let dynamic_url = format!("http://127.0.0.1:{actual_port}/index.html");
    assert!(is_exempt_embedded_loopback_url(&dynamic_url, None));

    let dynamic_localhost = format!("http://localhost:{actual_port}/index.html");
    assert!(is_exempt_embedded_loopback_url(&dynamic_localhost, None));

    assert!(registry.stop_session_server(session_id));
    assert!(!registry.has_active_server_on_authority(&dynamic_authority));
    assert!(!is_exempt_embedded_loopback_url(&dynamic_url, None));
}
