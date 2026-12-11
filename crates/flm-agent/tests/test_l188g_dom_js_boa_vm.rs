// verification-level: V5
//! End-to-end V5 tests for `L188.G(4)` headless `boa_engine` (`dom-js`) pure-Rust JS VM + DOM
//! host bindings:
//! 1. Real interactive counter app (`addEventListener('click', ...)` closure persistence,
//!    `textContent`, `classList`, `getAttribute`/`setAttribute`, `console.log`).
//! 2. Interactive form + dynamic `createElement` / `appendChild` / `querySelectorAll` /
//!    `innerHTML` / `JSON` serialization.
//! 3. Strict `DoS` bounds: infinite loop `while(true){}` -> `DomJsError::FuelExhausted`,
//!    unbounded recursion -> `DomJsError::RecursionLimitExceeded`, DOM node flood ->
//!    `DomJsError::MemoryLimitExceeded`, oversized script -> `DomJsError::MemoryLimitExceeded`.
#![cfg(all(test, feature = "dom-js"))]
#![forbid(unsafe_code)]

use std::time::Instant;

use flm_agent::{
    Tool,
    tools::{
        WebViewInspectTool, WebViewSession,
        webview_backend::{WebSandboxBackendPreference, WebSandboxConfig},
        webview_dom_js::{
            DomJsError, DomJsLimits, close_dom_js_session, evaluate_dom_js_with_limits,
            reset_dom_js_session,
        },
    },
};
use serde_json::json;

const COUNTER_HTML: &str = r#"<!DOCTYPE html>
<html>
<head><title>Boa Counter</title></head>
<body>
  <h1 id="heading">Counter Demo</h1>
  <p id="count" data-value="0">Count: 0</p>
  <button id="inc-btn" class="btn">Increment</button>
  <button id="reset-btn" class="btn">Reset</button>
  <script>
    let count = 0;
    const display = document.getElementById('count');
    const incBtn = document.getElementById('inc-btn');
    const resetBtn = document.getElementById('reset-btn');
    incBtn.addEventListener('click', () => {
      count += 1;
      display.textContent = 'Count: ' + count;
      display.setAttribute('data-value', String(count));
      incBtn.classList.toggle('active');
      console.log('incremented', JSON.stringify({ count }));
    });
    resetBtn.addEventListener('click', () => {
      count = 0;
      display.textContent = 'Count: 0';
      display.setAttribute('data-value', '0');
      incBtn.classList.remove('active');
    });
  </script>
</body>
</html>"#;

const TODO_FORM_HTML: &str = r#"<!DOCTYPE html>
<html>
<head><title>Boa Form</title></head>
<body>
  <input id="item-input" type="text" placeholder="Add task" />
  <button id="add-btn">Add</button>
  <ul id="items"></ul>
  <p id="summary">Items: 0</p>
  <script>
    const input = document.getElementById('item-input');
    const list = document.getElementById('items');
    const summary = document.getElementById('summary');
    const addBtn = document.getElementById('add-btn');
    let lastTyped = '';
    input.addEventListener('input', () => {
      lastTyped = input.value;
    });
    addBtn.addEventListener('click', () => {
      const text = (input.value || lastTyped).trim();
      if (!text) return;
      const li = document.createElement('li');
      li.className = 'todo-item';
      li.textContent = text;
      list.appendChild(li);
      input.value = '';
      const total = document.querySelectorAll('#items li.todo-item').length;
      summary.textContent = 'Items: ' + total;
      document.title = 'Boa Form (' + total + ')';
    });
  </script>
</body>
</html>"#;

fn make_dom_only_tool(ws: &std::path::Path) -> WebViewInspectTool {
    let cfg = WebSandboxConfig::new()
        .with_backend_mode(WebSandboxBackendPreference::EmbeddedDomEngine)
        .with_allow_js_eval(true);
    WebViewInspectTool::new()
        .with_sandbox_config(cfg)
        .with_workspace_root(ws.to_path_buf())
}

#[test]
fn test_l188g_boa_dom_js_interactive_counter_closures_and_classlist() {
    let tmp = tempfile::tempdir().expect("tempdir");
    std::fs::write(tmp.path().join("counter.html"), COUNTER_HTML).expect("write counter.html");
    let tool = make_dom_only_tool(tmp.path());
    let sid = "l188g-boa-counter";

    let nav = tool
        .execute_sync(&json!({
            "action": "navigate",
            "session_id": sid,
            "url": "counter.html",
        }))
        .expect("navigate counter.html");
    assert_eq!(nav["title"], "Boa Counter");
    assert!(
        nav["visible_text_summary"]
            .as_str()
            .expect("summary")
            .contains("Count: 0")
    );

    // Click #inc-btn twice: closure state `count` persists across clicks (0 -> 1 -> 2).
    let click1 = tool
        .execute_sync(&json!({
            "action": "click",
            "session_id": sid,
            "selector": "#inc-btn",
        }))
        .expect("click 1");
    assert!(
        click1["visible_text_summary"]
            .as_str()
            .expect("summary1")
            .contains("Count: 1"),
        "expected Count: 1 after first click, got: {click1}"
    );
    let has_active_after_1 = tool
        .execute_sync(&json!({
            "action": "evaluate",
            "session_id": sid,
            "script": "document.getElementById('inc-btn').classList.contains('active')",
        }))
        .expect("check active class");
    assert_eq!(has_active_after_1["result"], "true");

    let click2 = tool
        .execute_sync(&json!({
            "action": "click",
            "session_id": sid,
            "selector": "#inc-btn",
        }))
        .expect("click 2");
    assert!(
        click2["visible_text_summary"]
            .as_str()
            .expect("summary2")
            .contains("Count: 2"),
        "expected Count: 2 after second click, got: {click2}"
    );

    let data_val = tool
        .execute_sync(&json!({
            "action": "evaluate",
            "session_id": sid,
            "script": "document.getElementById('count').getAttribute('data-value')",
        }))
        .expect("read data-value attribute");
    assert_eq!(data_val["result"], "2");

    let logs = tool
        .execute_sync(&json!({
            "action": "get_console_logs",
            "session_id": sid,
        }))
        .expect("get_console_logs");
    let log_messages: Vec<&str> = logs["logs"]
        .as_array()
        .expect("logs array")
        .iter()
        .filter_map(|entry| entry["message"].as_str())
        .collect();
    assert!(
        log_messages
            .iter()
            .any(|msg| msg.contains(r#"incremented {"count":2}"#)),
        "expected console.log JSON output, got: {log_messages:?}"
    );

    // Reset click clears counter back to 0.
    let reset = tool
        .execute_sync(&json!({
            "action": "click",
            "session_id": sid,
            "selector": "#reset-btn",
        }))
        .expect("reset click");
    assert!(
        reset["visible_text_summary"]
            .as_str()
            .expect("reset summary")
            .contains("Count: 0")
    );
    close_dom_js_session(sid);
}

#[test]
fn test_l188g_boa_dom_js_form_input_and_dynamic_create_element() {
    let tmp = tempfile::tempdir().expect("tempdir");
    std::fs::write(tmp.path().join("todo.html"), TODO_FORM_HTML).expect("write todo.html");
    let tool = make_dom_only_tool(tmp.path());
    let sid = "l188g-boa-todo";

    tool.execute_sync(&json!({
        "action": "navigate",
        "session_id": sid,
        "url": "todo.html",
    }))
    .expect("navigate todo.html");

    for item in ["Buy milk", "Ship L188.G"] {
        tool.execute_sync(&json!({
            "action": "input",
            "session_id": sid,
            "selector": "#item-input",
            "value": item,
        }))
        .expect("input task");
        tool.execute_sync(&json!({
            "action": "click",
            "session_id": sid,
            "selector": "#add-btn",
        }))
        .expect("click add");
    }

    let snap = tool
        .execute_sync(&json!({
            "action": "snapshot",
            "session_id": sid,
        }))
        .expect("snapshot");
    assert_eq!(snap["title"], "Boa Form (2)");
    let summary = snap["visible_text_summary"].as_str().expect("summary");
    assert!(
        summary.contains("Buy milk"),
        "missing first item: {summary}"
    );
    assert!(
        summary.contains("Ship L188.G"),
        "missing second item: {summary}"
    );
    assert!(
        summary.contains("Items: 2"),
        "missing item count: {summary}"
    );

    let inner_html = tool
        .execute_sync(&json!({
            "action": "evaluate",
            "session_id": sid,
            "script": "document.getElementById('items').innerHTML",
        }))
        .expect("read innerHTML");
    let html_str = inner_html["result"].as_str().expect("innerHTML str");
    assert!(html_str.contains("<li class=\"todo-item\">Buy milk</li>"));
    assert!(html_str.contains("<li class=\"todo-item\">Ship L188.G</li>"));

    close_dom_js_session(sid);
}

#[test]
fn test_l188g_boa_dom_js_dos_fuel_recursion_and_memory_limits() {
    let mut session = WebViewSession::new("l188g-boa-dos");
    session.html_source =
        Some("<!DOCTYPE html><html><body><div id=\"root\"></div></body></html>".to_owned());
    reset_dom_js_session(&mut session);

    let tight_limits = DomJsLimits {
        max_loop_iterations: 5_000,
        max_recursion_depth: 32,
        max_stack_size: 1_024,
        max_host_ops: 200,
        max_dom_nodes: 64,
        max_dom_text_bytes: 4_096,
        max_script_bytes: 4_096,
    };

    // 1. Infinite loop DoS MUST terminate deterministically with FuelExhausted in milliseconds!
    let t0 = Instant::now();
    let loop_err = evaluate_dom_js_with_limits(&mut session, "while (true) {}", tight_limits)
        .expect_err("while(true){} must fail with FuelExhausted");
    assert_eq!(
        loop_err,
        DomJsError::FuelExhausted {
            limit: tight_limits.max_loop_iterations
        }
    );
    assert!(
        t0.elapsed().as_secs() < 2,
        "infinite loop must terminate rapidly, took {:?}",
        t0.elapsed()
    );

    // 2. Unbounded recursion MUST terminate with RecursionLimitExceeded or StackLimitExceeded!
    let rec_err = evaluate_dom_js_with_limits(
        &mut session,
        "function inf(n) { return inf(n + 1); } inf(0);",
        tight_limits,
    )
    .expect_err("unbounded recursion must fail");
    assert!(
        matches!(
            rec_err,
            DomJsError::RecursionLimitExceeded { .. } | DomJsError::StackLimitExceeded { .. }
        ),
        "expected recursion/stack limit error, got: {rec_err:?}"
    );

    // 3. DOM node allocation bomb MUST fail with MemoryLimitExceeded!
    let mem_err = evaluate_dom_js_with_limits(
        &mut session,
        "const r = document.getElementById('root'); for (let i = 0; i < 200; i++) { r.appendChild(document.createElement('div')); }",
        tight_limits,
    )
    .expect_err("DOM node flood must hit MemoryLimitExceeded");
    assert!(
        matches!(mem_err, DomJsError::MemoryLimitExceeded { .. }),
        "expected MemoryLimitExceeded, got: {mem_err:?}"
    );

    // 4. Oversized script input MUST fail immediately with MemoryLimitExceeded!
    let huge_script = " ".repeat(tight_limits.max_script_bytes + 1);
    let size_err = evaluate_dom_js_with_limits(&mut session, &huge_script, tight_limits)
        .expect_err("oversized script must fail");
    assert!(
        matches!(size_err, DomJsError::MemoryLimitExceeded { .. }),
        "expected MemoryLimitExceeded for oversized script, got: {size_err:?}"
    );

    close_dom_js_session("l188g-boa-dos");
}
