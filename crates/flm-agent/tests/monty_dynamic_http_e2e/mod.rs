#![forbid(unsafe_code)]
//! E2E tests for stateful dynamic Python `HTTPServer` handlers inside embedded `monty` (zero host
//! `CPython` subprocesses) and console/network error telemetry in `webview_inspect`.

use flm_agent::{
    AgentProfile, FlmConfig, HostCapabilities, ModelCapabilities, SessionExecutionMode,
    SharedWorkspaceContext, ToolCallingStyle, ToolName, WorkspaceContext,
    terminal::{FlmBoxEngine, TerminalEngine},
    tools::{WebNetworkError, WebViewActionPayload, WebViewInspectOutput, WebViewSessionRegistry},
};

use super::{reserve_ephemeral_port, wait_for_loopback_server_ready};

#[cfg(test)]
fn assemble_monty_only_workspace(
    ws_root: &std::path::Path,
) -> (flm_agent::ToolRegistry, std::path::PathBuf) {
    let mut cfg = FlmConfig::default();
    cfg.sandbox.app_local_root = ws_root.to_string_lossy().into_owned();
    cfg.execution.default_mode = SessionExecutionMode::Yolo;
    cfg.shell.use_internal_shell = true;
    cfg.web_sandbox.allow_js_eval = true;
    cfg.web_sandbox.backend_mode =
        flm_agent::tools::WebSandboxBackendPreference::EmbeddedDomEngine.into();
    cfg.network.allowed_domains = vec!["127.0.0.1".to_owned(), "localhost".to_owned()];

    let model_caps = ModelCapabilities {
        tool_calling: ToolCallingStyle::PromptedParser,
        ..ModelCapabilities::default()
    };
    let mut assembled = AgentProfile::assemble(&cfg, HostCapabilities::desktop(), &model_caps)
        .expect("AgentProfile::assemble must succeed");
    let ws_ctx = WorkspaceContext::new(ws_root).expect("create WorkspaceContext");
    let canonical_ws = ws_ctx.root().to_path_buf();
    assembled
        .registry
        .set_workspace_context(SharedWorkspaceContext::new(ws_ctx));
    (assembled.registry, canonical_ws)
}

/// Single-page todo UI served statically by the embedded `monty` HTTP server.
const TODO_SPA_INDEX_HTML: &str = r#"<!DOCTYPE html>
<html>
<head><title>Monty Todo SPA</title></head>
<body>
  <h1>Tasks</h1>
  <div id="todo-list">loading</div>
  <div id="meta-info">hits:0</div>
  <input id="todo-input" type="text" value="" placeholder="New task" />
  <button id="add-todo-btn" onclick="addTodo()">Add Task</button>
  <button id="del-first-btn" onclick="deleteTodo(1)">Delete First</button>
  <script>
    function renderTodos(payload) {
      var items = payload.todos || [];
      var labels = items.map(function(t) {
        return '#' + t.id + ':' + t.title + (t.done ? '[done]' : '');
      });
      document.getElementById('todo-list').textContent = labels.length ? labels.join(' | ') : 'empty';
      document.getElementById('meta-info').textContent = 'hits:' + payload.api_hits + ' tag:' + (payload.last_tag || '');
    }
    function refreshTodos() {
      return fetch('/api/todos').then(function(r) { return r.json(); }).then(renderTodos);
    }
    function addTodo() {
      var title = document.getElementById('todo-input').value;
      return fetch('/api/todos', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Client-Tag': 'spa-ui' },
        body: JSON.stringify({ title: title })
      }).then(function() { return refreshTodos(); });
    }
    function deleteTodo(id) {
      return fetch('/api/todos/' + id, { method: 'DELETE' })
        .then(function() { return refreshTodos(); });
    }
    refreshTodos();
  </script>
</body>
</html>"#;

/// Python source of the stateful todo CRUD API server bound to loopback `port`.
fn todo_api_server_script(port: u16) -> String {
    format!(
        r#"import json
import os
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse

DB_PATH = "todos.json"
API_HITS = 0
LAST_CLIENT_TAG = "boot"

if not os.path.exists(DB_PATH):
    with open(DB_PATH, "w") as f:
        f.write(json.dumps({{"next_id": 2, "todos": [{{"id": 1, "title": "seed-task", "done": False}}]}}))

def load_db():
    with open(DB_PATH, "r") as f:
        return json.loads(f.read())

def save_db(state):
    with open(DB_PATH, "w") as f:
        f.write(json.dumps(state))

class TodoApiHandler(SimpleHTTPRequestHandler):
    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        global API_HITS
        parsed = urlparse(self.path)
        if parsed.path == "/api/todos":
            API_HITS = API_HITS + 1
            db = load_db()
            self._send_json(200, {{"todos": db["todos"], "api_hits": API_HITS, "last_tag": LAST_CLIENT_TAG}})
            return
        return SimpleHTTPRequestHandler.do_GET(self)

    def do_POST(self):
        global API_HITS, LAST_CLIENT_TAG
        if self.path != "/api/todos":
            self.send_error(404, "Unknown POST endpoint")
            return
        API_HITS = API_HITS + 1
        LAST_CLIENT_TAG = self.headers.get("X-CLIENT-TAG", "missing")
        length = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        db = load_db()
        created = {{"id": db["next_id"], "title": str(body["title"]), "done": False}}
        db["next_id"] = db["next_id"] + 1
        db["todos"].append(created)
        save_db(db)
        self.send_response(201)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps(created))

    def do_PUT(self):
        global API_HITS
        if not self.path.startswith("/api/todos/"):
            self.send_error(404, "Not Found")
            return
        API_HITS = API_HITS + 1
        target_id = int(self.path.split("/")[-1])
        patch = json.loads(self.rfile.read().decode("utf-8"))
        db = load_db()
        for item in db["todos"]:
            if item["id"] == target_id:
                item["done"] = bool(patch.get("done", False))
                save_db(db)
                self._send_json(200, item)
                return
        self.send_error(404, "Todo not found")

    def do_DELETE(self):
        global API_HITS
        if not self.path.startswith("/api/todos/"):
            self.send_error(404, "Not Found")
            return
        API_HITS = API_HITS + 1
        target_id = int(self.path.split("/")[-1])
        db = load_db()
        before = len(db["todos"])
        db["todos"] = [t for t in db["todos"] if t["id"] != target_id]
        if len(db["todos"]) == before:
            self.send_error(404, "Todo not found")
            return
        save_db(db)
        self._send_json(200, {{"deleted": target_id}})

srv = HTTPServer(("127.0.0.1", {port}), TodoApiHandler)
srv.serve_forever()
"#
    )
}

#[tokio::test]
async fn test_monty_embedded_dynamic_http_server_fullstack_todo_spa_crud_and_reload_e2e() {
    let temp = tempfile::tempdir().expect("create temp workspace");
    let port = reserve_ephemeral_port().expect("reserve loopback port");
    let (reg, canonical_ws) = assemble_monty_only_workspace(temp.path());

    let write_tool = ToolName::new("write_file");
    reg.dispatch(
        &write_tool,
        &serde_json::json!({"path": "index.html", "content": TODO_SPA_INDEX_HTML}),
        None,
    )
    .await
    .expect("write index.html");
    reg.dispatch(
        &write_tool,
        &serde_json::json!({"path": "helper.ts", "content": "export const VERSION: number = 42;\n"}),
        None,
    )
    .await
    .expect("write helper.ts");

    // Launch full-stack dynamic server ONLY via embedded Monty `python` tool (zero host CPython!).
    let py_code = todo_api_server_script(port);

    let py_tool = ToolName::new("python");
    let start_out = reg
        .dispatch(&py_tool, &serde_json::json!({"code": py_code}), None)
        .await
        .expect("start embedded Monty HTTPServer");
    let started_url = start_out["result"].as_str().expect("server url result");
    assert!(started_url.starts_with("http://127.0.0.1:"), "{start_out}");
    let bound_port: u16 = started_url
        .trim_start_matches("http://127.0.0.1:")
        .split('/')
        .next()
        .and_then(|s| s.parse().ok())
        .expect("parse bound port");
    assert!(wait_for_loopback_server_ready(bound_port).await);
    let base_url = format!("http://127.0.0.1:{bound_port}");

    // 1. Navigate: static `index.html` falls through with OBSERVER_SHIM_JS and runs initial `GET /api/todos`.
    let wv = ToolName::new("webview_inspect");
    let nav1 = reg
        .dispatch(
            &wv,
            &serde_json::json!({"action": "navigate", "session_id": "monty-todo-spa", "url": format!("{base_url}/index.html")}),
            None,
        )
        .await
        .expect("navigate to index.html");
    assert_eq!(nav1["title"], "Monty Todo SPA");
    let summary1 = nav1["visible_text_summary"].as_str().unwrap_or("");
    assert!(
        summary1.contains("#1:seed-task"),
        "initial GET failed: {nav1}"
    );
    assert!(
        summary1.contains("hits:1"),
        "in-memory counter missing: {nav1}"
    );
    assert!(
        nav1.get("console_errors").is_none() && nav1.get("network_errors").is_none(),
        "clean page must have empty omitted error vectors: {nav1}"
    );

    // Static fallthrough still live-transpiles workspace `.ts` assets cleanly.
    let ts_resp = reg
        .dispatch(
            &ToolName::new("http_fetch"),
            &serde_json::json!({"url": format!("{base_url}/helper.ts")}),
            None,
        )
        .await
        .expect("fetch live-transpiled helper.ts");
    let ts_js = ts_resp["content"].as_str().unwrap_or("");
    assert!(
        ts_js.contains("VERSION = 42") && !ts_js.contains(": number"),
        "static fallthrough must preserve live .ts transpilation: {ts_js}"
    );

    // 2. Create a todo via UI input + click (`fetch POST /api/todos` with case-insensitive custom header).
    reg.dispatch(
        &wv,
        &serde_json::json!({"action": "input", "session_id": "monty-todo-spa", "selector": "#todo-input", "text": "ship-monty-api"}),
        None,
    )
    .await
    .expect("type new todo");
    let after_add = reg
        .dispatch(
            &wv,
            &serde_json::json!({"action": "click", "session_id": "monty-todo-spa", "selector": "#add-todo-btn"}),
            None,
        )
        .await
        .expect("click add button");
    let summary_add = after_add["visible_text_summary"].as_str().unwrap_or("");
    assert!(
        summary_add.contains("#1:seed-task | #2:ship-monty-api"),
        "expected both todos after POST: {after_add}"
    );
    assert!(
        summary_add.contains("tag:spa-ui"),
        "case-insensitive self.headers.get('X-CLIENT-TAG') must match: {after_add}"
    );

    // 3. Update todo #2 via JS `fetch PUT /api/todos/2` and delete todo #1 via `#del-first-btn` click.
    reg.dispatch(
        &wv,
        &serde_json::json!({
            "action": "evaluate",
            "session_id": "monty-todo-spa",
            "script": "fetch('/api/todos/2', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ done: true }) })"
        }),
        None,
    )
    .await
    .expect("evaluate PUT /api/todos/2");
    let after_del = reg
        .dispatch(
            &wv,
            &serde_json::json!({"action": "click", "session_id": "monty-todo-spa", "selector": "#del-first-btn"}),
            None,
        )
        .await
        .expect("click delete first button");
    let summary_del = after_del["visible_text_summary"].as_str().unwrap_or("");
    assert!(
        !summary_del.contains("seed-task") && summary_del.contains("#2:ship-monty-api[done]"),
        "deleted todo must be gone and updated todo marked done: {after_del}"
    );

    // 4. Verify `GET /api/todos` directly AND verify workspace `todos.json` persistence on disk.
    let api_get = reg
        .dispatch(
            &ToolName::new("http_fetch"),
            &serde_json::json!({"url": format!("{base_url}/api/todos")}),
            None,
        )
        .await
        .expect("direct GET /api/todos");
    let api_body: serde_json::Value =
        serde_json::from_str(api_get["content"].as_str().unwrap_or("{}")).expect("parse API JSON");
    assert_eq!(api_body["todos"].as_array().map(Vec::len), Some(1));
    assert_eq!(api_body["todos"][0]["title"], "ship-monty-api");
    assert_eq!(api_body["todos"][0]["done"], true);

    let disk_db: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(canonical_ws.join("todos.json"))
            .expect("read persisted todos.json"),
    )
    .expect("parse todos.json");
    assert_eq!(disk_db["todos"].as_array().map(Vec::len), Some(1));
    assert_eq!(disk_db["todos"][0]["title"], "ship-monty-api");

    // 5. Full page reload (`navigate`): verifies persisted state reloads AND module-level API_HITS stayed live!
    let reloaded = reg
        .dispatch(
            &wv,
            &serde_json::json!({"action": "navigate", "session_id": "monty-todo-spa", "url": format!("{base_url}/index.html")}),
            None,
        )
        .await
        .expect("reload index.html");
    let reload_summary = reloaded["visible_text_summary"].as_str().unwrap_or("");
    // 8 API requests total: initial GET (1), POST (2), post-add refresh GET (3),
    // PUT (4), DELETE (5), post-delete refresh GET (6), direct http_fetch GET (7),
    // and reload GET (8).
    assert!(
        reload_summary.contains("#2:ship-monty-api[done]")
            && !reload_summary.contains("seed-task")
            && reload_summary.contains("hits:8")
            && reload_summary.contains("tag:spa-ui"),
        "reload must reflect persisted CRUD state + stateful Monty globals: {reloaded}"
    );
}

const RESTART_SUBDIR: &str = "site";
const RESTART_VERSION_PATH: &str = "/api/version";
const RESTART_DELETE_PATH: &str = "/api/items/1";
const RESTART_V1_BODY: &str = "handler-v1";
const RESTART_V2_BODY: &str = "handler-v2";
const RESTART_DELETED_BODY: &str = "deleted-by-v2";
const LOOPBACK_URL_PREFIX: &str = "http://127.0.0.1:";
const RAW_HTTP_IO_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Versioned handler script; `chdir` moves into [`RESTART_SUBDIR`] first and `with_delete` adds `do_DELETE`.
fn versioned_handler_script(
    port: u16,
    version_body: &str,
    chdir: bool,
    with_delete: bool,
) -> String {
    let chdir_line = if chdir {
        format!("os.chdir(\"{RESTART_SUBDIR}\")")
    } else {
        String::new()
    };
    let delete_method = if with_delete {
        format!(
            r#"
    def do_DELETE(self):
        self._send_text(200, "{RESTART_DELETED_BODY}")
"#
        )
    } else {
        String::new()
    };
    format!(
        r#"import os
from http.server import HTTPServer, BaseHTTPRequestHandler

{chdir_line}

class VersionedHandler(BaseHTTPRequestHandler):
    def _send_text(self, code, text):
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send_text(200, "{version_body}")
{delete_method}
srv = HTTPServer(("127.0.0.1", {port}), VersionedHandler)
srv.serve_forever()
"#
    )
}

/// Sends one raw `HTTP/1.1` request with `Connection: close` and returns the full response text.
async fn raw_http_request(
    port: u16,
    method: &'static str,
    path: &'static str,
) -> std::io::Result<String> {
    tokio::task::spawn_blocking(move || {
        use std::io::{Read, Write};
        let mut stream = std::net::TcpStream::connect(("127.0.0.1", port))?;
        stream.set_read_timeout(Some(RAW_HTTP_IO_TIMEOUT))?;
        let request =
            format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        stream.write_all(request.as_bytes())?;
        let mut response = String::new();
        stream.read_to_string(&mut response)?;
        Ok(response)
    })
    .await
    .map_err(std::io::Error::other)?
}

/// Port of the `http://127.0.0.1:<port>/...` URL returned by a server-start script.
fn bound_port_of(start_out: &serde_json::Value) -> Result<u16, String> {
    let url = start_out["result"]
        .as_str()
        .ok_or_else(|| format!("no server url in start result: {start_out}"))?;
    let rest = url.trim_start_matches(LOOPBACK_URL_PREFIX);
    let authority = rest.split('/').next().unwrap_or(rest);
    authority
        .parse::<u16>()
        .map_err(|err| format!("no port in server url {url}: {err}"))
}

#[tokio::test]
async fn test_monty_http_server_restart_after_chdir_replaces_handler_on_same_port_e2e() {
    let temp = tempfile::tempdir().expect("create temp workspace");
    let port = reserve_ephemeral_port().expect("reserve loopback port");
    let (reg, _canonical_ws) = assemble_monty_only_workspace(temp.path());
    reg.dispatch(
        &ToolName::new("write_file"),
        &serde_json::json!({"path": format!("{RESTART_SUBDIR}/index.html"), "content": "<p>site</p>"}),
        None,
    )
    .await
    .expect("write site/index.html");

    let py_tool = ToolName::new("python");
    let first = reg
        .dispatch(
            &py_tool,
            &serde_json::json!({"code": versioned_handler_script(port, RESTART_V1_BODY, false, false)}),
            None,
        )
        .await
        .expect("start v1 server at workspace root");
    assert_eq!(bound_port_of(&first), Ok(port), "{first}");
    assert!(wait_for_loopback_server_ready(port).await);
    let v1 = raw_http_request(port, "GET", RESTART_VERSION_PATH)
        .await
        .expect("raw loopback request");
    assert!(v1.ends_with(RESTART_V1_BODY), "{v1}");
    let v1_delete = raw_http_request(port, "DELETE", RESTART_DELETE_PATH)
        .await
        .expect("raw loopback request");
    assert!(v1_delete.starts_with("HTTP/1.1 501"), "{v1_delete}");

    // Restart on the same port from a different directory with a handler that adds `do_DELETE`.
    let second = reg
        .dispatch(
            &py_tool,
            &serde_json::json!({"code": versioned_handler_script(port, RESTART_V2_BODY, true, true)}),
            None,
        )
        .await
        .expect("restart v2 server from subdirectory");
    assert_eq!(
        bound_port_of(&second),
        Ok(port),
        "restart must keep the requested port instead of an ephemeral one: {second}"
    );
    assert!(wait_for_loopback_server_ready(port).await);
    let v2 = raw_http_request(port, "GET", RESTART_VERSION_PATH)
        .await
        .expect("raw loopback request");
    assert!(
        v2.ends_with(RESTART_V2_BODY),
        "stale handler still serving: {v2}"
    );
    let v2_delete = raw_http_request(port, "DELETE", RESTART_DELETE_PATH)
        .await
        .expect("raw loopback request");
    assert!(
        v2_delete.starts_with("HTTP/1.1 200") && v2_delete.ends_with(RESTART_DELETED_BODY),
        "{v2_delete}"
    );
}

#[tokio::test]
async fn test_flm_box_python3_base_http_request_handler_patch_and_telemetry_errors_e2e() {
    let temp = tempfile::tempdir().expect("create temp workspace");
    let port = reserve_ephemeral_port().expect("reserve loopback port");
    let (reg, canonical_ws) = assemble_monty_only_workspace(temp.path());

    // Write broken-API diagnostic page + `server.py` using `BaseHTTPRequestHandler` & `SimpleHTTPRequestHandler`.
    std::fs::write(
        canonical_ws.join("diag.html"),
        r#"<!DOCTYPE html>
<html>
<head><title>Telemetry Check</title></head>
<body>
  <p id="state">probing</p>
  <script>
    console.error("boom: widget failed");
    fetch('/api/broken').then(function(r) {
      document.getElementById('state').textContent = 'broken_status=' + r.status;
    });
    fetch('/api/missing', { method: 'POST', body: '{}' });
  </script>
</body>
</html>"#,
    )
    .expect("write diag.html");

    std::fs::write(
        canonical_ws.join("server.py"),
        format!(
            r#"import json
from http.server import HTTPServer, SimpleHTTPRequestHandler

PATCHED = {{"count": 0}}

class DiagHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/broken":
            self.send_response(500, "Internal Error")
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{{"error":"db_down"}}')
            return
        if self.path == "/api/patched":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(PATCHED))
            return
        return super().do_GET()

    def do_POST(self):
        self.send_error(404, "Route not found")

    def do_PATCH(self):
        data = json.loads(self.rfile.read().decode("utf-8"))
        PATCHED["count"] = PATCHED["count"] + int(data.get("delta", 1))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(PATCHED).encode("utf-8"))

srv = HTTPServer(("127.0.0.1", {port}), DiagHandler)
print(srv.base_url)
srv.serve_forever()
"#
        ),
    )
    .expect("write server.py");

    // Launch via `flm-box` embedded `python3 server.py` (zero OS subprocess).
    let ws_str = canonical_ws.to_str().expect("utf8 workspace root");
    let os_vfs_impl = flm_box::OsBoxVfs::new(ws_str);
    let vfs_root = flm_box::BoxVfs::root_path(&os_vfs_impl).to_owned();
    let os_vfs = std::sync::Arc::new(os_vfs_impl);
    let mut box_engine = FlmBoxEngine::with_box_vfs(os_vfs, vfs_root);
    let launch_blk = box_engine
        .exec("python3 server.py")
        .expect("execute python3 server.py in flm-box");
    assert_eq!(
        launch_blk.exit_code,
        Some(0),
        "stderr: {}",
        launch_blk.stderr_lossy()
    );
    let base_url = launch_blk.stdout_lossy().trim().to_owned();
    let bound_port: u16 = base_url
        .trim_start_matches("http://127.0.0.1:")
        .parse()
        .expect("parse flm-box server port");
    assert!(wait_for_loopback_server_ready(bound_port).await);

    // Verify `do_PATCH` mutates in-memory handler state.
    let patch_out = reg
        .dispatch(
            &ToolName::new("http_request"),
            &serde_json::json!({
                "url": format!("{base_url}/api/patched"),
                "method": "PATCH",
                "headers": {"Content-Type": "application/json"},
                "body": {"kind": "json", "value": {"delta": 5}},
            }),
            None,
        )
        .await
        .expect("PATCH /api/patched");
    assert_eq!(patch_out["status_code"], 200, "{patch_out}");
    assert_eq!(patch_out["json_body"]["count"], 5);

    // Inspect `diag.html` via `webview_inspect` and verify typed console_errors + network_errors!
    let wv = ToolName::new("webview_inspect");
    let raw_inspect = reg
        .dispatch(
            &wv,
            &serde_json::json!({
                "action": "navigate",
                "session_id": "diag-telemetry-e2e",
                "url": format!("{base_url}/diag.html")
            }),
            None,
        )
        .await
        .expect("navigate diag.html");

    let typed: WebViewInspectOutput =
        serde_json::from_value(raw_inspect.clone()).expect("deserialize WebViewInspectOutput");
    let WebViewActionPayload::DomState(dom) = typed.payload else {
        panic!("expected DomState payload, got: {raw_inspect}");
    };
    assert!(
        dom.visible_text_summary.contains("broken_status=500"),
        "fetch wrapper must preserve original Response status and return value: {dom:?}"
    );
    assert!(
        dom.console_errors
            .iter()
            .any(|msg| msg.contains("boom: widget failed")),
        "expected console.error('boom: widget failed') in console_errors: {:?}",
        dom.console_errors
    );
    assert!(
        dom.network_errors.contains(&WebNetworkError {
            url: "/api/broken".to_owned(),
            method: "GET".to_owned(),
            status: 500,
            error: None,
        }),
        "expected 500 GET /api/broken in network_errors: {:?}",
        dom.network_errors
    );
    assert!(
        dom.network_errors.contains(&WebNetworkError {
            url: "/api/missing".to_owned(),
            method: "POST".to_owned(),
            status: 404,
            error: None,
        }),
        "expected 404 POST /api/missing in network_errors: {:?}",
        dom.network_errors
    );

    // Verify OBSERVER_SHIM_JS contains browser-side error/unhandledrejection/fetch wrappers.
    let shim = flm_agent::tools::webview_backend::OBSERVER_SHIM_JS;
    assert!(shim.contains("unhandledrejection") && shim.contains("network_errors"));
    assert!(
        WebViewSessionRegistry::shared()
            .has_active_server_on_authority(&format!("127.0.0.1:{bound_port}"))
    );
}
