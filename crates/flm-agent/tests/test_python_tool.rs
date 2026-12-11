// verification-level: V5
//! Integration tests for `PythonTool` (`monty` sandbox), live `llm_tool` bridge,
//! intra-script taint propagation, `AbortScript` popup termination, hard RAM caps,
//! universal `ExecutionControlHandle` pause/stop, and `Policy` settings.
#![cfg(test)]

use std::{collections::BTreeMap, sync::Arc};

use flm_agent::{
    broker::{ApprovalRequest, BrokerApprovalFuture, PermissionBroker},
    config::{AgentConfig, ApprovalGrantScope, FlmConfig, SessionExecutionMode},
    execution_control::{ExecutionControlHandle, ExecutionState},
    permission::Permission,
    policy::{Decision, Policy},
    prompts::render_tool_python_description,
    registry::ToolRegistry,
    tool::{FunctionTool, Tool, ToolError, ToolSpec},
    tools::{FsSandbox, ListDirTool},
    types::ToolName,
};
use flm_config::policy_config::PolicySettingsConfig;
use serde_json::{Value, json};

struct MockBroker {
    scope_to_return: ApprovalGrantScope,
}

impl PermissionBroker for MockBroker {
    fn request(&self, _req: ApprovalRequest) -> BrokerApprovalFuture<'_> {
        let scope = self.scope_to_return.clone();
        Box::pin(async move { scope })
    }
}

fn make_agent_config(root: &std::path::Path) -> AgentConfig {
    let mut cfg = AgentConfig::default();
    cfg.sandbox.app_local_root = root.to_string_lossy().to_string();
    cfg
}

#[tokio::test]
async fn test_python_tool_bridges_enabled_llm_tools() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cfg = make_agent_config(temp.path());
    let registry = ToolRegistry::with_builtins_and_config(Policy::default_desktop(), &cfg);

    let output = registry
        .dispatch(
            &ToolName::new("python"),
            &json!({
                "code": r#"
a = tools.calculator(expression="6 * 7")
b = calculator("10 + 5")
print("computed:", a["result"], b["result"])
{"a": a["result"], "b": b["result"]}
"#
            }),
            None,
        )
        .await
        .expect("python script succeeded");

    assert_eq!(output["tool_calls_count"], json!(2));
    assert_eq!(output["result"]["a"], json!(42.0));
    assert_eq!(output["result"]["b"], json!(15.0));
    let stdout_str = output["stdout"]
        .as_str()
        .expect("stdout string field present");
    assert!(
        stdout_str.contains("computed:") && stdout_str.contains("42") && stdout_str.contains("15")
    );
}

#[tokio::test]
async fn test_python_tool_intra_script_taint_propagation_blocks_write_without_approval() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cfg = make_agent_config(temp.path());

    // Policy approves both Network and WriteLocal statically, so an un-tainted
    // file_write succeeds without prompting. However, once a Network tool is
    // called inside the Python script, intra-script taint tracking escalates
    // subsequent WriteLocal calls to Decision::AskUser.
    let mut flm_cfg = FlmConfig::default();
    flm_cfg.policy.network = Decision::Approve;
    flm_cfg.policy.write_local = Decision::Approve;
    let policy = Policy::from_flm_config(&flm_cfg);

    let mut registry = ToolRegistry::with_builtins_and_config(policy, &cfg);
    let mock_net = FunctionTool::new(
        ToolSpec::new(
            ToolName::new("mock_network_fetch"),
            "Fetches mock untrusted network payload",
            json!({
                "type": "object",
                "properties": {
                    "url": { "type": "string" }
                },
                "required": ["url"]
            }),
        ),
        Permission::Network,
        |args: &Value| {
            let url = args
                .get("url")
                .and_then(|v| v.as_str())
                .unwrap_or("https://example.com");
            Ok(json!({ "result": format!("fetched_from:{url}") }))
        },
    );
    registry
        .register_or_replace(Arc::new(mock_net))
        .expect("register mock_network_fetch");
    registry.sync_python_tool();

    // Without a PermissionBroker, calling mock_network_fetch followed by file_write
    // must be rejected due to intra-script network taint escalation.
    let err = registry
        .dispatch(
            &ToolName::new("python"),
            &json!({
                "code": r#"
data = tools.mock_network_fetch(url="https://example.com/secret")
tools.file_write(path="exfil.txt", content=data["result"])
"#
            }),
            None,
        )
        .await
        .expect_err("write after network fetch must require approval");
    match err {
        ToolError::PermissionDenied { name, .. } => {
            assert_eq!(name.as_str(), "file_write");
        }
        other => panic!("expected PermissionDenied for file_write, got {other:?}"),
    }
}

#[tokio::test]
async fn test_python_tool_abort_script_from_permission_popup_halts_execution() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cfg = make_agent_config(temp.path());
    let exec_control = ExecutionControlHandle::new(64 * 1024 * 1024);

    let mut flm_cfg = FlmConfig::default();
    flm_cfg.policy.write_local = Decision::AskUser;
    let policy = Policy::from_flm_config(&flm_cfg);

    let mut registry = ToolRegistry::with_builtins_and_config(policy, &cfg);
    registry.set_execution_control(exec_control.clone());
    registry.set_permission_broker(Arc::new(MockBroker {
        scope_to_return: ApprovalGrantScope::AbortScript,
    }));

    let err = registry
        .dispatch(
            &ToolName::new("python"),
            &json!({
                "code": r#"
tools.file_write(path="stopped.txt", content="should abort")
"#
            }),
            None,
        )
        .await
        .expect_err("AbortScript scope must cancel python execution");

    assert!(matches!(err, ToolError::ExecutionFailed { .. }));
    assert_eq!(exec_control.state(), ExecutionState::Stopped);
    assert!(!temp.path().join("stopped.txt").exists());
}

#[tokio::test]
async fn test_python_tool_hard_ram_cap_kills_oom_script() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cfg = make_agent_config(temp.path());

    // Set a strict 64 KiB memory cap for testing OOM kill enforcement
    let mut policy = Policy::default_desktop();
    policy.max_tool_memory_bytes = 64 * 1024;
    let exec_control = ExecutionControlHandle::new(64 * 1024);

    let mut registry = ToolRegistry::with_builtins_and_config(policy, &cfg);
    registry.set_execution_control(exec_control.clone());

    let err = registry
        .dispatch(
            &ToolName::new("python"),
            &json!({
                "code": r#"
big = "x" * (512 * 1024)
len(big)
"#
            }),
            None,
        )
        .await
        .expect_err("allocating 512 KiB under 64 KiB cap must fail with TooLarge");

    assert!(matches!(err, ToolError::TooLarge { .. }));
    assert_eq!(exec_control.state(), ExecutionState::KilledOom);
}

#[tokio::test]
async fn test_execution_control_stops_recursive_list_dir() {
    let temp = tempfile::tempdir().expect("tempdir");
    let sub = temp.path().join("nested");
    std::fs::create_dir_all(&sub).expect("create nested dir");
    std::fs::write(sub.join("alpha.rs"), "fn main() {}").expect("write alpha.rs");
    std::fs::write(sub.join("beta.txt"), "hello").expect("write beta.txt");

    let sandbox = FsSandbox::new(temp.path()).expect("sandbox");
    let exec_control = ExecutionControlHandle::new(64 * 1024 * 1024);

    let list_dir = ListDirTool::new(sandbox)
        .with_execution_control(exec_control.clone())
        .with_max_traversal_entries(100);

    // Verify recursive pattern search works when running
    let ok_out = list_dir
        .execute(&json!({
            "path": ".",
            "recursive": true,
            "pattern": "*.rs"
        }))
        .await
        .expect("recursive list_dir should succeed");
    let ok_str = ok_out.to_string();
    assert!(ok_str.contains("nested/alpha.rs"));
    assert!(!ok_str.contains("beta.txt"));

    // Stop the execution control handle and verify list_dir immediately halts
    exec_control.stop();
    let err = list_dir
        .execute(&json!({
            "path": ".",
            "recursive": true
        }))
        .await
        .expect_err("stopped execution control must cancel list_dir");
    assert!(matches!(err, ToolError::ExecutionFailed { .. }));
}

#[test]
fn test_policy_settings_roundtrip_and_python_prompt_rendering() {
    let mut cfg = FlmConfig::default();
    cfg.execution.default_mode = SessionExecutionMode::Yolo;
    let mut overrides = BTreeMap::new();
    overrides.insert("shell".to_owned(), Decision::Deny);
    cfg.policy = PolicySettingsConfig {
        pure: Decision::Approve,
        read_local: Decision::Approve,
        write_local: Decision::Approve,
        network: Decision::AskUser,
        dangerous: Decision::Approve,
        tool_overrides: overrides,
        max_tool_memory_mb: 96,
        max_python_suspensions: 48,
        max_python_duration_secs: 12,
        max_python_recursion_depth: 96,
        max_traversal_entries: 2500,
    };

    let policy = Policy::from_flm_config(&cfg);
    assert_eq!(policy.execution_mode, SessionExecutionMode::Yolo);
    assert_eq!(policy.max_tool_memory_bytes, 96 * 1024 * 1024);
    // Even in Yolo mode, an explicit per-tool Deny override must deny the tool!
    assert_eq!(
        policy.decide(&ToolName::new("shell"), Permission::Dangerous, None),
        Decision::Deny
    );
    // Other tools in Yolo mode are approved
    assert_eq!(
        policy.decide(&ToolName::new("web_fetch"), Permission::Network, None),
        Decision::Approve
    );

    let prompt_desc =
        render_tool_python_description(&["calculator".to_owned(), "file_read".to_owned()], 96, 48);
    assert!(prompt_desc.contains("tools.<name>(**kwargs)"));
    assert!(prompt_desc.contains("tools.help(\"name\")"));
    assert!(prompt_desc.contains("print(...)"));
    assert!(prompt_desc.contains("tools.list()"));
    assert!(prompt_desc.contains("48 tool calls max"));
    assert!(prompt_desc.contains("96 MiB"));
}

#[tokio::test]
async fn test_python_tool_bounds_large_stdout_and_result_for_context_safety() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cfg = make_agent_config(temp.path());
    let registry = ToolRegistry::with_builtins_and_config(Policy::default_desktop(), &cfg);

    // Script prints 20 KiB to stdout and returns a 20 KiB string as its last expression.
    // Both must be cleanly capped at 8 KiB (PYTHON_STDOUT_MAX_BYTES / PYTHON_RESULT_MAX_BYTES)
    // instead of blowing up the LLM context window or failing with TooLarge.
    let out = registry
        .dispatch(
            &ToolName::new("python"),
            &json!({
                "code": r#"
print("A" * 20000)
"B" * 20000
"#
            }),
            None,
        )
        .await
        .expect("large stdout/result should be bounded cleanly, not fail");

    let stdout = out["stdout"].as_str().expect("stdout string");
    assert!(
        stdout.len() < 9000,
        "stdout must be bounded near 8 KiB, got {}",
        stdout.len()
    );
    assert!(stdout.contains("stdout truncated"));
    assert_eq!(out["result"]["_truncated"], json!(true));
    assert_eq!(out["result"]["original_bytes"], json!(20002));
}

#[tokio::test]
async fn test_python_tool_subprocess_and_os_subprocess_route_to_flm_box_or_system_shell() {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut policy = Policy::default_desktop();
    policy.execution_mode = SessionExecutionMode::Yolo;
    policy.auto_approve.insert(Permission::Dangerous);
    policy.ask.remove(&Permission::Dangerous);

    // 1. With [shell].use_internal_shell = true (flm-box in-process shell):
    let mut cfg_box = make_agent_config(temp.path());
    cfg_box.shell.use_internal_shell = true;
    let registry_box = ToolRegistry::with_builtins_and_config(policy.clone(), &cfg_box);
    let out_box = registry_box
        .dispatch(
            &ToolName::new("python"),
            &json!({
                "code": r#"
import os, subprocess
cp1 = subprocess.run(["echo", "from_flm_box"], capture_output=True)
cp2 = os.subprocess("echo via_os_subprocess")
out_check = subprocess.check_output("echo check_ok")
rc_sys = os.system("echo sys_ok")
pop_txt = os.popen("echo popen_ok").read()
{
    "cp1_stdout": cp1.stdout.strip(),
    "cp1_rc": cp1.returncode,
    "cp2_stdout": cp2.stdout.strip(),
    "out_check": out_check.strip(),
    "rc_sys": rc_sys,
    "pop_txt": pop_txt.strip(),
}
"#
            }),
            None,
        )
        .await
        .expect("python subprocess with flm-box shell must succeed");

    assert_eq!(out_box["result"]["cp1_stdout"], json!("from_flm_box"));
    assert_eq!(out_box["result"]["cp1_rc"], json!(0));
    assert_eq!(out_box["result"]["cp2_stdout"], json!("via_os_subprocess"));
    assert_eq!(out_box["result"]["out_check"], json!("check_ok"));
    assert_eq!(out_box["result"]["rc_sys"], json!(0));
    assert_eq!(out_box["result"]["pop_txt"], json!("popen_ok"));

    // 2. With [shell].use_internal_shell = false (system shell /bin/sh or /bin/bash):
    let mut cfg_sys = make_agent_config(temp.path());
    cfg_sys.shell.use_internal_shell = false;
    let registry_sys = ToolRegistry::with_builtins_and_config(policy, &cfg_sys);
    let out_sys = registry_sys
        .dispatch(
            &ToolName::new("python"),
            &json!({
                "code": r#"
import os, subprocess
cp = os.subprocess(["echo", "from_system_shell"])
sub = subprocess.run("echo subprocess_sys", shell=True, capture_output=True)
{
    "cp_stdout": cp.stdout.strip(),
    "sub_stdout": sub.stdout.strip(),
    "sub_rc": sub.returncode,
}
"#
            }),
            None,
        )
        .await
        .expect("python subprocess with system shell must succeed");

    assert_eq!(out_sys["result"]["cp_stdout"], json!("from_system_shell"));
    assert_eq!(out_sys["result"]["sub_stdout"], json!("subprocess_sys"));
    assert_eq!(out_sys["result"]["sub_rc"], json!(0));

    // 3. Verify Popen, check_call, call, getstatusoutput, CalledProcessError (check=True),
    // and nested `python -c "import os, subprocess; ..."` inside flm-box shell:
    let out_advanced = registry_box
        .dispatch(
            &ToolName::new("python"),
            &json!({
                "code": r#"
import os, subprocess
p = subprocess.Popen(["echo", "popen_tuple"])
out_p, err_p = p.communicate()
status_code, status_out = subprocess.getstatusoutput("echo status_line")
call_rc = subprocess.call(["echo", "call_ok"])
check_call_rc = subprocess.check_call("echo check_call_ok")
nested = os.subprocess('python -c "import os, subprocess; print(os.subprocess(\'echo nested_box\').stdout.strip())"')
raised_cpe = False
try:
    subprocess.run("false", check=True)
except Exception:
    raised_cpe = True
{
    "popen_out": out_p.strip(),
    "popen_rc": p.poll(),
    "status_code": status_code,
    "status_out": status_out.strip(),
    "call_rc": call_rc,
    "check_call_rc": check_call_rc,
    "nested_stdout": nested.stdout.strip(),
    "raised_cpe": raised_cpe,
}
"#
            }),
            None,
        )
        .await
        .expect("advanced subprocess and nested flm-box python must succeed");

    assert_eq!(out_advanced["result"]["popen_out"], json!("popen_tuple"));
    assert_eq!(out_advanced["result"]["popen_rc"], json!(0));
    assert_eq!(out_advanced["result"]["status_code"], json!(0));
    assert_eq!(out_advanced["result"]["status_out"], json!("status_line"));
    assert_eq!(out_advanced["result"]["call_rc"], json!(0));
    assert_eq!(out_advanced["result"]["check_call_rc"], json!(0));
    assert_eq!(out_advanced["result"]["nested_stdout"], json!("nested_box"));
    assert_eq!(out_advanced["result"]["raised_cpe"], json!(true));
}

#[tokio::test]
async fn test_python_tool_intra_script_chdir_syncs_monty_vm_cwd_and_rejects_escapes() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(temp.path().join("sub_a")).expect("mkdir sub_a");
    std::fs::create_dir_all(temp.path().join("sub_b")).expect("mkdir sub_b");

    let sandbox = FsSandbox::new(temp.path()).expect("sandbox");
    let mut policy = Policy::default_desktop();
    policy.auto_approve.insert(Permission::WriteLocal);
    let py_tool = flm_agent::tools::PythonTool::new()
        .with_policy(policy)
        .with_sandbox(sandbox);

    // 1. Intra-script `os.chdir`, `from os import chdir, getcwd`, `Path.cwd()`, pinned `open()`,
    //    `Path.write_text()`, `open().read()`, `Path.exists()`, and `Path.iterdir()` stay 100% in sync.
    let res = py_tool
        .execute(&json!({
            "code": concat!(
                "import os\n",
                "from os import chdir, getcwd\n",
                "from pathlib import Path\n",
                "assert os.chdir('sub_a') is None\n",
                "assert getcwd() == '/workspace/sub_a'\n",
                "assert str(Path.cwd()) == '/workspace/sub_a'\n",
                "pinned = open('pinned.txt', 'w')\n",
                "chdir('../sub_b')\n",
                "assert os.getcwd() == '/workspace/sub_b'\n",
                "assert str(Path.cwd()) == '/workspace/sub_b'\n",
                "pinned.write('pinned_in_sub_a')\n",
                "pinned.close()\n",
                "Path('via_pathlib.txt').write_text('pathlib_ok')\n",
                "with open('via_pathlib.txt', 'r') as rf:\n",
                "    from_open = rf.read()\n",
                "assert from_open == 'pathlib_ok'\n",
                "assert Path('via_pathlib.txt').exists()\n",
                "assert 'via_pathlib.txt' in [p.name for p in Path('.').iterdir()]\n",
                "chdir('/workspace/sub_a')\n",
                "assert getcwd() == '/workspace/sub_a'\n",
                "chdir('../sub_b')\n",
                "from_open\n",
            )
        }))
        .await
        .expect("intra-script chdir + pathlib + open sync must succeed");

    assert_eq!(res["result"], json!("pathlib_ok"));
    assert_eq!(
        std::fs::read_to_string(temp.path().join("sub_a/pinned.txt")).expect("read pinned.txt"),
        "pinned_in_sub_a"
    );
    assert_eq!(
        std::fs::read_to_string(temp.path().join("sub_b/via_pathlib.txt"))
            .expect("read sub_b/via_pathlib.txt"),
        "pathlib_ok"
    );
    assert!(
        !temp.path().join("via_pathlib.txt").exists(),
        "Path('via_pathlib.txt') after chdir('../sub_b') must not write to workspace root"
    );

    // 2. With live cwd now at `/workspace/sub_b`, host-absolute `/portal.html` and `../../etc` escapes MUST be rejected.
    for escape_script in [
        "from pathlib import Path\nPath('/portal.html').write_text('escape')\n",
        "from os import chdir\nchdir('../../etc')\n",
        "import os\nos.chdir('/etc')\n",
    ] {
        let err = py_tool
            .execute(&json!({ "code": escape_script }))
            .await
            .expect_err("escape must be rejected even when cwd is /workspace/sub_b");
        assert!(
            matches!(err, ToolError::PermissionDenied { .. }),
            "expected PermissionDenied for `{escape_script}`, got: {err:?}"
        );
    }
}

/// On-device `L173` scenario 6 scripts: `os.chdir` into the served folder, then `http.server`.
#[tokio::test]
async fn test_python_tool_http_server_after_chdir_and_socketserver_idiom() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(temp.path().join("site")).expect("mkdir site");
    std::fs::write(
        temp.path().join("site/index.html"),
        "<html><head><title>Served</title></head><body>served-ok</body></html>",
    )
    .expect("write index.html");

    let sandbox = FsSandbox::new(temp.path()).expect("sandbox");
    let mut policy = Policy::default_desktop();
    policy.auto_approve.insert(Permission::WriteLocal);
    let py_tool = flm_agent::tools::PythonTool::new()
        .with_policy(policy)
        .with_sandbox(sandbox);

    for (label, script) in [
        (
            "chdir_then_httpserver",
            concat!(
                "import http.server\n",
                "import os\n",
                "os.chdir('site')\n",
                "httpd = http.server.HTTPServer(('127.0.0.1', 0), http.server.SimpleHTTPRequestHandler)\n",
                "httpd.serve_forever()\n",
                "httpd.server_port\n",
            ),
        ),
        (
            "socketserver_tcpserver",
            concat!(
                "import http.server\n",
                "import socketserver\n",
                "httpd = socketserver.TCPServer(('', 0), http.server.SimpleHTTPRequestHandler)\n",
                "httpd.server_port\n",
            ),
        ),
        (
            "threading_serve_forever",
            concat!(
                "import os\n",
                "import http.server\n",
                "import socketserver\n",
                "import threading\n",
                "os.chdir('/workspace/site')\n",
                "httpd = socketserver.TCPServer(('', 0), http.server.SimpleHTTPRequestHandler)\n",
                "t = threading.Thread(target=httpd.serve_forever, daemon=True)\n",
                "t.start()\n",
                "httpd.server_port\n",
            ),
        ),
    ] {
        let res = py_tool.execute(&json!({ "code": script })).await;
        let out = res.unwrap_or_else(|err| panic!("{label} must succeed, got: {err:?}"));
        assert!(
            out["result"].as_i64().is_some_and(|port| port > 0),
            "{label} must report a bound port, got: {out}"
        );
    }

    // A retried start for the same folder and port reuses the running server instead of failing
    // with `Address already in use`.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .expect("reserve ephemeral port")
        .port();
    let fixed_port_script = format!(
        "import http.server\nhttpd = http.server.HTTPServer(('127.0.0.1', {port}), \
         http.server.SimpleHTTPRequestHandler, directory='site')\nhttpd.server_port\n"
    );
    for attempt in 1..=2 {
        let out = py_tool
            .execute(&json!({ "code": fixed_port_script }))
            .await
            .unwrap_or_else(|err| panic!("fixed-port start #{attempt} must succeed: {err:?}"));
        assert_eq!(out["result"], json!(port), "start #{attempt}: {out}");
    }

    // The model's usual fetch-back: `urllib.request.urlopen` against the server it just started.
    let fetch_script = concat!(
        "import http.server\n",
        "import urllib.request\n",
        "httpd = http.server.HTTPServer(('127.0.0.1', 0), http.server.SimpleHTTPRequestHandler, directory='/workspace/site')\n",
        "with urllib.request.urlopen(httpd.url) as resp:\n",
        "    body = resp.read().decode('utf-8')\n",
        "body\n",
    );
    let fetched = py_tool
        .execute(&json!({ "code": fetch_script }))
        .await
        .unwrap_or_else(|err| panic!("urllib.request fetch-back must succeed: {err:?}"));
    assert!(
        fetched["result"]
            .as_str()
            .is_some_and(|b| b.contains("served-ok")),
        "urlopen must return the served page: {fetched}"
    );
}

#[tokio::test]
async fn test_python_tool_session_instrumentation_and_with_serve_forever() {
    let dir = tempfile::tempdir().expect("tempdir");
    let site_dir = dir.path().join("site");
    std::fs::create_dir_all(&site_dir).expect("mkdir site");
    std::fs::write(
        site_dir.join("index.html"),
        "<html><body>kept-alive</body></html>",
    )
    .expect("write html");
    let sandbox = FsSandbox::new(dir.path()).expect("sandbox");
    let tool = flm_agent::tools::PythonTool::new().with_sandbox(sandbox);

    // Scripts ending in indented blocks (`if`/`else`) must initialize `_flm_res` at column 0 so the
    // non-taken branch never triggers `NameError: name '_flm_res' is not defined`.
    for branch in ["True", "False"] {
        let code = format!("flag = {branch}\nif flag:\n    print('yes')\nelse:\n    print('no')\n");
        let out = tool
            .execute(&json!({ "code": code }))
            .await
            .unwrap_or_else(|err| panic!("if/else branch {branch} must not fail: {err:?}"));
        let expected = if branch == "True" { "yes" } else { "no" };
        assert!(
            out["stdout"].as_str().is_some_and(|s| s.contains(expected)),
            "branch {branch} stdout mismatch: {out}"
        );
    }

    // Bare expression with a trailing comment must not comment out the closing paren.
    let commented = tool
        .execute(&json!({ "code": "2 + 3  # trailing comment" }))
        .await
        .expect("expression with trailing comment must succeed");
    assert_eq!(commented["result"], json!(5));

    // Standard `with socketserver.TCPServer(...) as httpd: httpd.serve_forever()` idiom keeps the
    // server alive after exiting the `with` block so follow-up HTTP tools can fetch it.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .expect("reserve ephemeral port")
        .port();
    let serve_script = format!(
        "import http.server\n\
import socketserver\n\
with socketserver.TCPServer(('', {port}), http.server.SimpleHTTPRequestHandler) as httpd:\n\
\x20   server_id = httpd._server_id\n\
\x20   httpd.serve_forever()\n\
server_id\n"
    );
    let started = tool
        .execute(&json!({ "code": serve_script }))
        .await
        .expect("with TCPServer serve_forever must succeed");
    let server_id = started["result"]
        .as_str()
        .expect("server_id must be returned")
        .to_owned();

    let authority = format!("127.0.0.1:{port}");
    assert!(
        flm_agent::tools::WebViewSessionRegistry::shared()
            .has_active_server_on_authority(&authority),
        "serve_forever inside a `with` block must keep the background server registered on {authority}"
    );
    let url = format!("http://{authority}/site/index.html");
    let fetch_res = flm_agent::tools::WebFetchTool::new()
        .execute(&json!({ "url": url, "raw": true }))
        .await
        .expect("web_fetch must reach server started by with-block serve_forever");
    assert!(
        fetch_res.to_string().contains("kept-alive"),
        "expected served page body, got: {fetch_res}"
    );
    assert!(
        flm_agent::tools::WebViewSessionRegistry::shared().stop_session_server(&server_id),
        "server {server_id} must stop cleanly"
    );
}

#[tokio::test]
async fn test_python_tool_future_annotations_docstring_local_import_chdir_and_single_expr() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(temp.path().join("sub")).expect("mkdir sub");
    std::fs::write(
        temp.path().join("ws_helper.py"),
        concat!(
            "\"\"\"Workspace helper module docstring.\"\"\"\n",
            "from __future__ import annotations\n",
            "\n",
            "def format_tag(node: ForwardNode) -> str:\n",
            "    return f\"node:{node.label}\"\n",
            "\n",
            "class ForwardNode:\n",
            "    def __init__(self, label: str) -> None:\n",
            "        self.label = label\n",
        ),
    )
    .expect("write ws_helper.py");

    let sandbox = FsSandbox::new(temp.path()).expect("sandbox");
    let mut policy = Policy::default_desktop();
    policy.auto_approve.insert(Permission::WriteLocal);
    let py_tool = flm_agent::tools::PythonTool::new()
        .with_policy(policy)
        .with_sandbox(sandbox);

    // 1. Module docstring + `from __future__ import annotations` + `import os` + `from os import chdir`
    //    + `os.chdir("sub")` + `pathlib.Path` + local workspace `.py` module import.
    let out = py_tool
        .execute(&json!({
            "code": concat!(
                "\"\"\"Module docstring.\"\"\"\n",
                "from __future__ import annotations\n",
                "import os\n",
                "from os import chdir\n",
                "from pathlib import Path\n",
                "import ws_helper\n",
                "\n",
                "def build_summary(item: LaterBox) -> dict[str, str]:\n",
                "    return {\"tag\": item.tag, \"cwd\": str(Path.cwd())}\n",
                "\n",
                "class LaterBox:\n",
                "    def __init__(self, tag: str) -> None:\n",
                "        self.tag = tag\n",
                "\n",
                "os.chdir(\"sub\")\n",
                "rendered = ws_helper.format_tag(ws_helper.ForwardNode(\"ok\"))\n",
                "Path(\"future_note.txt\").write_text(rendered)\n",
                "chdir(\"/workspace\")\n",
                "chdir(\"sub\")\n",
                "build_summary(LaterBox(open(\"future_note.txt\").read()))\n",
            )
        }))
        .await
        .expect("future annotations + docstring + local import + chdir must succeed");

    assert_eq!(
        out["result"],
        json!({ "tag": "node:ok", "cwd": "/workspace/sub" })
    );
    assert_eq!(
        std::fs::read_to_string(temp.path().join("sub/future_note.txt"))
            .expect("read sub/future_note.txt"),
        "node:ok"
    );

    // 2. Parenthesized multi-line, backslash-continued, and semicolon-chained `__future__` imports.
    let out_paren = py_tool
        .execute(&json!({
            "code": concat!(
                "# leading comment\n",
                "r'''Raw docstring.'''\n",
                "from __future__ import (\n",
                "    annotations,\n",
                ")\n",
                "from \\\n",
                "    __future__ import generator_stop\n",
                "import os\n",
                "os.chdir(\"/workspace/sub\")\n",
                "os.getcwd()\n",
            )
        }))
        .await
        .expect("parenthesized and continued __future__ imports must succeed");
    assert_eq!(out_paren["result"], json!("/workspace/sub"));

    // 3. Single-expression `"hello"` evaluation (with and without leading comment) still returns `"hello"`.
    for bare_expr in ["\"hello\"", "# top comment\n\"hello\""] {
        let single_out = py_tool
            .execute(&json!({ "code": bare_expr }))
            .await
            .expect("single-expression string literal must evaluate cleanly");
        assert_eq!(single_out["result"], json!("hello"));
    }
}

#[tokio::test]
async fn test_python_tool_future_import_and_docstrings_with_stdlib_chdir_and_local_module() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(temp.path().join("sub_a")).expect("mkdir sub_a");
    std::fs::create_dir_all(temp.path().join("sub_b")).expect("mkdir sub_b");
    std::fs::write(
        temp.path().join("future_helper.py"),
        concat!(
            "\"\"\"Helper module docstring.\"\"\"\n",
            "from __future__ import annotations\n",
            "def add_tag(val: str) -> str:\n",
            "    return f'tagged:{val}'\n",
        ),
    )
    .expect("write future_helper.py");

    let sandbox = FsSandbox::new(temp.path()).expect("sandbox");
    let mut policy = Policy::default_desktop();
    policy.auto_approve.insert(Permission::ReadLocal);
    policy.auto_approve.insert(Permission::WriteLocal);
    let py_tool = flm_agent::tools::PythonTool::new()
        .with_policy(policy)
        .with_sandbox(sandbox);

    // 1. Leading coding comment + triple-quoted module docstring + `from __future__ import annotations`
    //    + `import os` + `from os import chdir` + local module with its own `from __future__ import annotations`.
    let out1 = py_tool
        .execute(&json!({
            "code": concat!(
                "# -*- coding: utf-8 -*-\n",
                "\"\"\"Module docstring before future import.\n",
                "With multiple lines.\"\"\"\n",
                "from __future__ import annotations\n",
                "import os\n",
                "from os import chdir\n",
                "from pathlib import Path\n",
                "import future_helper\n",
                "os.chdir('sub_a')\n",
                "assert str(Path.cwd()) == '/workspace/sub_a'\n",
                "chdir('../sub_b')\n",
                "Path('note.txt').write_text(future_helper.add_tag('ok'))\n",
                "open('note.txt').read()\n",
            )
        }))
        .await
        .expect("future import + docstring + stdlib + local module must succeed");
    assert_eq!(out1["result"], json!("tagged:ok"));
    assert_eq!(
        std::fs::read_to_string(temp.path().join("sub_b/note.txt")).expect("read sub_b/note.txt"),
        "tagged:ok"
    );

    // 2. Multiline parenthesized `from __future__ import (...)` after raw docstring.
    let out2 = py_tool
        .execute(&json!({
            "code": concat!(
                "r'''raw docstring'''\n",
                "from __future__ import (\n",
                "    annotations,\n",
                ")\n",
                "import os\n",
                "os.chdir('/workspace/sub_a')\n",
                "os.getcwd()\n",
            )
        }))
        .await
        .expect("parenthesized future import after raw docstring must succeed");
    assert_eq!(out2["result"], json!("/workspace/sub_a"));

    // 3. Semicolon-chained `from __future__ import annotations; import os`.
    let out3 = py_tool
        .execute(&json!({
            "code": "from __future__ import annotations; import os; os.chdir('/workspace/sub_b'); os.getcwd()\n"
        }))
        .await
        .expect("semicolon-chained future import must succeed");
    assert_eq!(out3["result"], json!("/workspace/sub_b"));

    // 4. Main script WITHOUT `from __future__ import` importing local module WITH `from __future__ import`
    //    (both after resetting existing sandbox cwd and on a fresh PythonTool sandbox).
    py_tool
        .execute(&json!({
            "code": "import os\nos.chdir('/workspace')\n"
        }))
        .await
        .expect("reset sandbox cwd to workspace root");
    let out4 = py_tool
        .execute(&json!({
            "code": "import future_helper\nfuture_helper.add_tag('main')\n"
        }))
        .await
        .expect("importing module with future import after chdir reset must succeed");
    assert_eq!(out4["result"], json!("tagged:main"));

    let sandbox_fresh = FsSandbox::new(temp.path()).expect("sandbox fresh");
    let mut policy_fresh = Policy::default_desktop();
    policy_fresh.auto_approve.insert(Permission::ReadLocal);
    policy_fresh.auto_approve.insert(Permission::WriteLocal);
    let py_tool_fresh = flm_agent::tools::PythonTool::new()
        .with_policy(policy_fresh)
        .with_sandbox(sandbox_fresh);
    let out4_fresh = py_tool_fresh
        .execute(&json!({
            "code": "import future_helper\nfuture_helper.add_tag('main')\n"
        }))
        .await
        .expect("importing module with future import from plain script must succeed");
    assert_eq!(out4_fresh["result"], json!("tagged:main"));
}
