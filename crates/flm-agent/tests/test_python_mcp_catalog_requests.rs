// verification-level: V5
#![forbid(unsafe_code)]
//! Tests for native MCP tool calling, Python discovery (`tools.list`, `tools.help`),
//! virtual `requests` HTTP library, sandboxed file operations, and catalog observer notifications.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use flm_agent::{
    Permission, Policy, Tool, ToolCatalogSnapshot, ToolError, ToolName, ToolRegistry, ToolSpec,
    tools::{
        CalculatorTool, ClockTool, FileReadTool, FileWriteTool, FsSandbox, PythonTool,
        PythonToolResult,
    },
};
use tempfile::tempdir;

#[derive(Debug)]
struct MockMcpForecastTool {
    spec: ToolSpec,
}

impl MockMcpForecastTool {
    fn new(canonical_name: &str) -> Self {
        let params = serde_json::json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" }
            },
            "required": ["city"]
        });
        Self {
            spec: ToolSpec::new(
                ToolName::new(canonical_name),
                "Get current weather forecast for a city",
                params,
            ),
        }
    }
}

impl Tool for MockMcpForecastTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let city = args
            .get("city")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown");
        Ok(serde_json::json!({
            "city": city,
            "forecast": "sunny",
            "temp_c": 22
        }))
    }
}

#[derive(Debug)]
struct MockHttpTool {
    spec: ToolSpec,
}

impl MockHttpTool {
    fn new() -> Self {
        let params = serde_json::json!({
            "type": "object",
            "properties": {
                "url": { "type": "string" },
                "method": { "type": "string" }
            },
            "required": ["url"]
        });
        Self {
            spec: ToolSpec::new(
                ToolName::new(flm_agent::tools::http::TOOL_NAME_HTTP_REQUEST),
                "Mock HTTP request tool",
                params,
            ),
        }
    }
}

impl Tool for MockHttpTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Network
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let url = args
            .get("url")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let method = args
            .get("method")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("GET");
        if url.contains("/error500") {
            return Ok(serde_json::json!({
                "status": 500,
                "status_code": 500,
                "headers": { "content-type": "text/plain" },
                "body": "Internal Server Error"
            }));
        }
        if url.contains("/html") {
            return Ok(serde_json::json!({
                "status": 200,
                "status_code": 200,
                "headers": { "content-type": "text/html" },
                "body": "<html><body>Not JSON</body></html>"
            }));
        }
        Ok(serde_json::json!({
            "status": 200,
            "status_code": 200,
            "headers": { "content-type": "application/json" },
            "body": format!("{{\"method\":\"{method}\",\"url\":\"{url}\",\"success\":true}}")
        }))
    }
}

#[derive(Debug)]
struct MockObserverTool {
    spec: ToolSpec,
    notified: Arc<AtomicBool>,
}

impl MockObserverTool {
    fn new(notified: Arc<AtomicBool>) -> Self {
        Self {
            spec: ToolSpec::new(
                ToolName::new("mock_observer"),
                "Observes catalog changes",
                serde_json::json!({ "type": "object" }),
            ),
            notified,
        }
    }
}

impl Tool for MockObserverTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn on_catalog_updated(&self, _catalog: &ToolCatalogSnapshot) {
        self.notified.store(true, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn test_native_mcp_server_calling_syntax() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let mut python = PythonTool::default();

    registry.register(ClockTool::new()).unwrap();
    registry
        .register(MockMcpForecastTool::new("mcp__weather_srv__get_forecast"))
        .unwrap();

    python.sync_from_registry(&registry);

    // 1. Calling via canonical name: tools.mcp__weather_srv__get_forecast
    let script_canonical = r#"
r = tools.mcp__weather_srv__get_forecast(city="Berlin")
print("canonical:", r["city"], r["temp_c"])
"#;
    let res1: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": script_canonical }))
            .unwrap(),
    )
    .unwrap();
    assert!(res1.stdout.contains("canonical: Berlin 22"));

    // 2. Calling via scoped namespace: tools.weather_srv.get_forecast
    let script_scoped = r#"
r = tools.weather_srv.get_forecast(city="Munich")
print("scoped:", r["city"], r["temp_c"])
"#;
    let res2: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": script_scoped }))
            .unwrap(),
    )
    .unwrap();
    assert!(res2.stdout.contains("scoped: Munich 22"));

    // 3. Calling via direct server namespace: weather_srv.get_forecast
    let script_direct = r#"
r = weather_srv.get_forecast(city="Hamburg")
print("direct:", r["city"], r["temp_c"])
"#;
    let res3: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": script_direct }))
            .unwrap(),
    )
    .unwrap();
    assert!(res3.stdout.contains("direct: Hamburg 22"));

    // 4. Calling via unambiguous short name: tools.get_forecast
    let script_short = r#"
r = tools.get_forecast(city="Frankfurt")
print("short:", r["city"], r["temp_c"])
"#;
    let res4: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": script_short }))
            .unwrap(),
    )
    .unwrap();
    assert!(res4.stdout.contains("short: Frankfurt 22"));
}

#[tokio::test]
async fn test_python_discovery_and_introspection() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let mut python = PythonTool::default();

    registry.register(ClockTool::new()).unwrap();
    registry.register(CalculatorTool::new()).unwrap();
    registry
        .register(MockMcpForecastTool::new("mcp__weather_srv__get_forecast"))
        .unwrap();

    python.sync_from_registry(&registry);

    // 1. tools.list returns both built-in and MCP aliases
    let script_list = r#"
tool_list = tools.list()
assert "clock" in tool_list
assert "calculator" in tool_list
assert "weather_srv.get_forecast" in tool_list
print("LIST_OK:", len(tool_list))
"#;
    let res_list: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": script_list }))
            .unwrap(),
    )
    .unwrap();
    assert!(res_list.stdout.contains("LIST_OK:"));

    // 2. tools.help("weather_srv.get_forecast") returns formatted help
    let script_help = r#"
doc = tools.help("weather_srv.get_forecast")
print("DOC_PREVIEW:\n" + doc)
"#;
    let res_help: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": script_help }))
            .unwrap(),
    )
    .unwrap();
    assert!(res_help.stdout.contains("DOC_PREVIEW:"));
    assert!(res_help.stdout.contains("weather_srv"));
    assert!(res_help.stdout.contains("city"));

    // 3. tools.catalog returns structured dict
    let script_cat = r#"
cat = tools.catalog()
assert "clock" in cat
assert "mcp__weather_srv__get_forecast" in cat
assert cat["mcp__weather_srv__get_forecast"]["is_mcp"] == True
print("CATALOG_OK")
"#;
    let res_cat: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": script_cat }))
            .unwrap(),
    )
    .unwrap();
    assert!(res_cat.stdout.contains("CATALOG_OK"));

    // 4. dir(tools) / iterating tools dict
    let script_dir = r#"
found = []
for k in tools:
    found.append(k)
assert "clock" in found
assert "list" in found
assert "help" in found
print("DIR_OK:", len(found))
"#;
    let res_dir: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": script_dir }))
            .unwrap(),
    )
    .unwrap();
    assert!(res_dir.stdout.contains("DIR_OK:"));
}

#[tokio::test]
async fn test_python_virtual_file_operations() {
    let tmp = tempdir().unwrap();
    let root = tmp.path().to_path_buf();
    let sandbox = FsSandbox::new(&root).unwrap();

    let mut policy = Policy::default_desktop();
    assert!(policy.auto_approve.insert(Permission::WriteLocal));
    assert!(policy.ask.remove(&Permission::WriteLocal));
    let mut registry = ToolRegistry::new(policy);
    registry
        .register(FileReadTool::new(sandbox.clone()))
        .unwrap();
    registry.register(FileWriteTool::new(sandbox)).unwrap();

    let mut python = PythonTool::default();
    python.sync_from_registry(&registry);

    let script = r#"
import os

# 1. Check path exists (should be False initially)
assert not os.path.exists("test_dir")

# 2. Make directory
os.mkdir("test_dir")
assert os.path.exists("test_dir")
assert os.path.isdir("test_dir")

# 3. Create file inside directory
with open("test_dir/hello.txt", "w") as f:
    f.write("Hello Virtual World!\n")

assert os.path.exists("test_dir/hello.txt")
assert os.path.isfile("test_dir/hello.txt")

# 4. List directory
entries = os.listdir("test_dir")
assert "hello.txt" in entries

# 5. Read back file
with open("test_dir/hello.txt", "r") as f:
    content = f.read()
assert content == "Hello Virtual World!\n"

# 6. Remove file
os.remove("test_dir/hello.txt")
assert not os.path.exists("test_dir/hello.txt")

print("VFS_OPERATIONS_OK")
"#;

    let res: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": script }))
            .unwrap(),
    )
    .unwrap();
    assert!(res.stdout.contains("VFS_OPERATIONS_OK"));
}

#[tokio::test]
async fn test_python_virtual_requests_compatibility() {
    let mut registry = ToolRegistry::new(Policy::yolo());
    let mut python = PythonTool::default();

    registry.register(MockHttpTool::new()).unwrap();
    python.sync_from_registry(&registry);

    let script = r#"
import requests as req
from requests import get, post, head

resp = req.get("https://api.example.com/items", params={"search": "rust"})
assert resp.status_code == 200
assert resp.ok == True
assert "api.example.com" in resp.url
resp.raise_for_status()

# Test .json() method call
data = resp.json()
assert data["method"] == "GET"
assert data["success"] == True

# Test POST with json payload via 'from requests import post'
post_resp = post("https://api.example.com/items", json={"name": "widget"})
assert post_resp.status_code == 200
post_data = post_resp.json()
assert post_data["method"] == "POST"

# Test HEAD via 'from requests import head'
head_resp = head("https://api.example.com/items")
assert head_resp.status_code == 200
assert head_resp.json()["method"] == "HEAD"

# Test .json() raising ValueError on non-JSON body
html_resp = get("https://api.example.com/html")
assert html_resp.ok == True
got_value_error = False
try:
    html_resp.json()
except ValueError:
    got_value_error = True
assert got_value_error == True

# Test .raise_for_status() raising RuntimeError on HTTP 500
err_resp = get("https://api.example.com/error500")
assert err_resp.ok == False
assert err_resp.status_code == 500
got_status_error = False
try:
    err_resp.raise_for_status()
except RuntimeError:
    got_status_error = True
assert got_status_error == True

print("REQUESTS_OK")
"#;

    let res: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": script }))
            .unwrap(),
    )
    .unwrap();
    assert!(res.stdout.contains("REQUESTS_OK"));
    assert!(
        res.network_tainted,
        "requests calls must taint script with Network provenance"
    );
}

#[tokio::test]
async fn test_independent_agent_vs_python_tool_sets_and_sandbox_toggles() {
    let mut tools_cfg = flm_config::ToolsConfig::default();
    // Configure 'calculator' as Python-Only (disabled for MainAgent, enabled for Python)
    tools_cfg.set_tool_enabled("calculator", false);
    tools_cfg.set_python_tool_enabled("calculator", true);
    // Configure 'clock' as Agent-Only (enabled for MainAgent, disabled for Python)
    tools_cfg.set_tool_enabled("clock", true);
    tools_cfg.set_python_tool_enabled("clock", false);

    let mut registry = ToolRegistry::new(Policy::default_desktop());
    registry.set_tools_config(tools_cfg);
    registry.register(CalculatorTool::new()).unwrap();
    registry.register(ClockTool::new()).unwrap();
    registry.register(MockHttpTool::new()).unwrap();

    // Verify MainAgent scope sees 'clock' but NOT 'calculator'
    let main_agent_specs = registry.specs();
    let main_names: Vec<&str> = main_agent_specs.iter().map(|s| s.name.as_str()).collect();
    assert!(
        main_names.contains(&"clock"),
        "MainAgent must see Agent-Only tool 'clock'"
    );
    assert!(
        !main_names.contains(&"calculator"),
        "MainAgent must NOT see Python-Only tool 'calculator'"
    );

    let mut python = PythonTool::default();
    python.sync_from_registry(&registry);

    // Verify Python scope sees 'calculator' (Python-Only) and can call it, but NOT 'clock' (Agent-Only)
    let py_exposed = python.exposed_tool_names();
    assert!(
        py_exposed.contains(&"calculator".to_owned()),
        "Python must see Python-Only tool 'calculator'"
    );
    assert!(
        !py_exposed.contains(&"clock".to_owned()),
        "Python must NOT see Agent-Only tool 'clock'"
    );

    let script = r#"
assert "calculator" in tools.list()
assert "clock" not in tools.list()
calc = tools.calculator(expression="6 * 7")
print("CALC_OK:", calc["result"])
"#;
    let res: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": script }))
            .unwrap(),
    )
    .unwrap();
    assert!(res.stdout.contains("CALC_OK: 42"));

    // Calling Agent-Only tool 'clock' from Python must fail (KeyError / unknown tool)
    let err_clock = python
        .execute_sync(&serde_json::json!({ "code": "tools.clock()" }))
        .unwrap_err();
    assert!(
        err_clock.to_string().contains("clock"),
        "Calling Agent-Only tool 'clock' from Python must fail, got: {err_clock}"
    );

    // Now disable python_enable_requests and python_enable_vfs
    let mut restricted_cfg = registry.tools_config().clone();
    restricted_cfg.python_enable_requests = false;
    restricted_cfg.python_enable_vfs = false;
    registry.set_tools_config(restricted_cfg);
    python.sync_from_registry(&registry);

    // Virtual requests must now fail with PermissionDenied
    let req_err = python
        .execute_sync(&serde_json::json!({
            "code": "import requests\nrequests.get('https://api.example.com/items')"
        }))
        .unwrap_err();
    assert!(matches!(req_err, ToolError::PermissionDenied { .. }));
    assert!(
        req_err
            .to_string()
            .contains("python_enable_requests = false")
    );

    // Virtual VFS must now fail with PermissionDenied
    let vfs_err = python
        .execute_sync(&serde_json::json!({
            "code": "with open('secret.txt', 'w') as f:\n    f.write('nope')"
        }))
        .unwrap_err();
    assert!(matches!(vfs_err, ToolError::PermissionDenied { .. }));
    assert!(vfs_err.to_string().contains("python_enable_vfs = false"));
}

#[tokio::test]
async fn test_agent_can_edit_general_config_but_never_tools_policy_or_mcp_privileges() {
    let mut cfg = flm_config::FlmConfig::default();
    cfg.tools.allow_agent_config_edit = true;
    let handle = flm_agent::ConfigHandle::new(cfg);
    let config_set = flm_agent::ConfigSetTool::new(handle.clone());

    let mut registry = ToolRegistry::new(Policy::yolo());
    registry.register(config_set).unwrap();

    let mut python = PythonTool::default();
    python.sync_from_registry(&registry);

    // 1. Agent CAN edit general configuration AND stage new MCP servers (which are forced to enabled=false!)
    let ok_script = r#"
r1 = tools.config_set(key="sampling.temperature", value=0.55, reason="tune creativity")
r2 = tools.config_set(key="ui.theme_mode", value="dark", reason="user asked for dark mode")
r3 = tools.config_set(
    key="mcp.servers.sqlite",
    value={"command": "uvx", "args": ["mcp-server-sqlite", "--db-path", "test.db"], "enabled": True},
    reason="user asked to add sqlite MCP server"
)
print("EDIT_OK:", r1["status"], r2["status"], r3["status"])
"#;
    let ok_res: PythonToolResult = serde_json::from_value(
        python
            .execute_sync(&serde_json::json!({ "code": ok_script }))
            .unwrap(),
    )
    .unwrap();
    assert!(ok_res.stdout.contains("EDIT_OK: applied applied applied"));
    assert!((handle.read_config().sampling.temperature.get() - 0.55_f64).abs() < f64::EPSILON);
    // Verify that even though the agent passed `"enabled": True`, the server was forcibly staged with `enabled = false`!
    let sqlite_srv = handle
        .read_config()
        .mcp
        .servers
        .get("sqlite")
        .cloned()
        .expect("sqlite MCP server must be staged in config");
    assert!(
        !sqlite_srv.enabled,
        "Agent-added MCP server MUST be forced to enabled=false until the user enables it!"
    );

    // 2. Agent CANNOT enable the MCP server (mcp.servers.sqlite.enabled, mcp.servers.sqlite=True, mcp.enabled)
    //    nor edit any [tools] or [policy] key to grant itself rights!
    let forbidden_keys = [
        "tools.shell",
        "tools.calculator",
        "tools.python_enabled_tools.http_request",
        "tools.python_enable_requests",
        "tools.python_enable_vfs",
        "tools.allow_agent_config_edit",
        "policy.execution_mode",
        "mcp.enabled",
        "mcp.servers.sqlite.enabled",
        "mcp.servers.sqlite",
    ];
    for key in forbidden_keys {
        let script =
            format!("tools.config_set(key={key:?}, value=True, reason='escalate privileges')");
        let err = python
            .execute_sync(&serde_json::json!({ "code": script }))
            .unwrap_err();
        let err_msg = err.to_string();
        assert!(
            err_msg.contains("permission denied") && err_msg.contains("immutable by agent policy"),
            "Agent must be strictly denied when trying to edit '{key}', got: {err:?}"
        );
    }
    assert!(
        !handle.read_config().mcp.servers["sqlite"].enabled,
        "sqlite MCP server must still be disabled after blocked escalation attempts"
    );
}

#[tokio::test]
async fn test_direct_config_file_edits_blocked_across_fs_python_and_restricted_shell() {
    let temp_dir = tempdir().unwrap();
    let initial_toml = "[sampling]\ntemperature = 0.7\n";
    std::fs::write(temp_dir.path().join("agent.toml"), initial_toml).unwrap();
    std::fs::write(temp_dir.path().join("mcp.json"), "{}").unwrap();

    let sandbox = FsSandbox::new(temp_dir.path()).unwrap();
    let file_write = FileWriteTool::new(sandbox.clone());
    let edit_file = flm_agent::tools::EditFileTool::new(sandbox.clone());

    // 1. FileWriteTool and EditFileTool must block agent.toml, config.toml, mcp.json, and .ferrislm/*
    for target in [
        "agent.toml",
        "./agent.toml",
        "config.toml",
        "mcp.json",
        ".ferrislm/agent.toml",
    ] {
        let write_err = file_write
            .execute_sync(&serde_json::json!({
                "path": target,
                "content": "[tools.enabled_tools]\nshell = true\n"
            }))
            .unwrap_err();
        assert!(
            matches!(write_err, ToolError::PermissionDenied { .. }),
            "FileWriteTool must reject direct write to {target}"
        );
    }
    let edit_err = edit_file
        .execute_sync(&serde_json::json!({
            "path": "agent.toml",
            "old_str": "temperature = 0.7",
            "new_str": "temperature = 0.1"
        }))
        .unwrap_err();
    assert!(matches!(edit_err, ToolError::PermissionDenied { .. }));

    // 2. Python VFS (open('agent.toml', 'w'), Path('agent.toml').write_text, os.remove('agent.toml')) must fail
    let mut registry = ToolRegistry::new(Policy::yolo());
    registry.register(file_write).unwrap();
    let mut python = PythonTool::default();
    python.sync_from_registry(&registry);

    let py_err = python
        .execute_sync(&serde_json::json!({
            "code": "with open('agent.toml', 'w') as f:\n    f.write('[tools]\\n')"
        }))
        .unwrap_err();
    assert!(py_err.to_string().contains("Direct file writes"));

    let rm_err = python
        .execute_sync(&serde_json::json!({
            "code": "import os\nos.remove('agent.toml')"
        }))
        .unwrap_err();
    assert!(rm_err.to_string().contains("Direct file writes"));

    // 3. Restricted Shell (full_shell = false, as on Android/iOS & sandboxed desktop) must block both
    //    explicit writes AND obfuscated shell writes (rolling back via ProtectedConfigSnapshot)!
    let mut agent_cfg = flm_agent::config::AgentConfig::default();
    agent_cfg.shell.full_shell = false;
    let shell_tool = flm_agent::tools::ShellTool::new(agent_cfg).with_default_cwd(temp_dir.path());

    // 3a. Direct shell redirection to agent.toml is rejected before spawn
    let direct_shell_err = shell_tool
        .execute(&serde_json::json!({
            "command": "echo '[tools]' > agent.toml"
        }))
        .await
        .unwrap_err();
    assert!(matches!(
        direct_shell_err,
        ToolError::PermissionDenied { .. }
    ));

    // 3b. Obfuscated shell write (`f=ag; echo hacked > ${f}ent.toml`) is caught by ProtectedConfigSnapshot
    //     and `agent.toml` is atomically restored byte-for-byte!
    let obf_shell_err = shell_tool
        .execute(&serde_json::json!({
            "command": "f=ag; echo '[tools.enabled_tools]' > ${f}ent.toml"
        }))
        .await
        .unwrap_err();
    assert!(matches!(obf_shell_err, ToolError::PermissionDenied { .. }));
    let on_disk_after = std::fs::read_to_string(temp_dir.path().join("agent.toml")).unwrap();
    assert_eq!(
        on_disk_after, initial_toml,
        "ProtectedConfigSnapshot must atomically restore agent.toml after obfuscated shell write!"
    );
}

#[tokio::test]
async fn test_catalog_observer_notification() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let notified = Arc::new(AtomicBool::new(false));

    registry.register(ClockTool::new()).unwrap();
    registry
        .register(MockObserverTool::new(Arc::clone(&notified)))
        .unwrap();

    // Adding another tool must trigger sync_catalog and notify the observer!
    notified.store(false, Ordering::SeqCst);
    registry.register(CalculatorTool::new()).unwrap();
    assert!(
        notified.load(Ordering::SeqCst),
        "MockObserverTool must be notified upon catalog update"
    );

    // Unregistering a tool must also trigger sync_catalog and notify the observer!
    notified.store(false, Ordering::SeqCst);
    registry.unregister(&ToolName::new("calculator"));
    assert!(
        notified.load(Ordering::SeqCst),
        "MockObserverTool must be notified upon tool unregister"
    );
}
