// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L73.B.2`:
//! Expose All `HostDeviceBridge` & System Tools Inside `monty` Python Scripts (`tools.<name>(**kwargs)`).
#![cfg(test)]

mod common;

use std::sync::Arc;

use common::TestDeviceBridge as SampleDeviceBridge;
use flm_agent::{
    Policy, Tool, ToolName, ToolRegistry,
    permission::Permission,
    sandbox::{SharedWorkspaceContext, WorkspaceContext},
    tool::{FunctionTool, ToolSpec},
    tools::{
        CalculatorTool, ClockTool, DeviceInfoTool,
        device::{DeviceInfoDto, DeviceStatusDto, HostDeviceBridge, register_all_device_tools},
        fs::{FileReadTool, FileWriteTool, FsSandbox},
        python::PythonTool,
    },
};
use serde_json::{Value, json};

#[tokio::test]
async fn test_python_script_chains_host_device_bridge_and_fs_tools_in_single_turn() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let ctx = WorkspaceContext::new(temp.path()).expect("workspace context");
    let workspace = SharedWorkspaceContext::new(ctx);
    let sandbox = FsSandbox::new(temp.path())
        .expect("create fs sandbox")
        .with_workspace_context(workspace.clone());

    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(
        SampleDeviceBridge::new()
            .with_info(DeviceInfoDto::sample_android())
            .with_status(DeviceStatusDto::sample_android_metered()),
    );

    let mut policy = Policy::default_desktop();
    policy.set_permission_class(Permission::WriteLocal, flm_agent::Decision::Approve);
    let mut registry = ToolRegistry::new(policy);
    registry.set_permission_broker(Arc::new(flm_agent::broker::AutoApproveBroker));
    registry
        .register(DeviceInfoTool::with_bridge(Some(Arc::clone(&bridge))))
        .expect("register device_info");
    register_all_device_tools(&mut registry, Arc::clone(&bridge))
        .expect("register all device tools");
    registry.register(ClockTool::new()).expect("register clock");
    registry
        .register(CalculatorTool::new())
        .expect("register calculator");
    registry
        .register(FileReadTool::new(sandbox.clone()))
        .expect("register file_read");
    registry
        .register(FileWriteTool::new(sandbox.clone()))
        .expect("register file_write");

    let mut python = PythonTool::new().with_workspace_context(workspace);
    python.sync_from_registry(&registry);

    let script = r#"
info = tools.device_info()
status = tools.device_status()
events = tools.calendar_query(
    start_time_iso="2026-09-20T00:00:00Z",
    end_time_iso="2026-09-20T23:59:59Z"
)
contacts = tools.contacts_search(query="Sarah")
loc = tools.device_location(include_reverse_geocode=True)
ocr = tools.media_ocr(path_or_uri="/tmp/receipt.png")
calc = tools.calculator(expression="4000 + 96")

report = (
    info["device_model"]
    + "|bat=" + str(status["battery_percent"])
    + "|therm=" + status["thermal_state"]
    + "|evt=" + str(len(events))
    + "|contact=" + contacts[0]["display_name"]
    + "|city=" + loc["city"]
    + "|ocr=" + ocr["engine_name"]
    + "|calc=" + str(calc["result"])
)
tools.file_write(path="daily_digest.txt", content=report)
saved = tools.file_read(path="daily_digest.txt")
print(saved["content"])
"#;

    let out = python
        .execute(&json!({ "code": script }))
        .await
        .expect("execute multi-tool python script");
    assert_eq!(out["network_tainted"], json!(true));

    let stdout_str = out["stdout"].as_str().unwrap_or("");
    assert!(
        stdout_str.contains("Pixel 9 Pro|bat=18|therm=fair")
            && stdout_str.contains("|city=Zurich|")
            && stdout_str.contains("|calc=4096"),
        "unexpected python stdout: {stdout_str}"
    );
    let on_disk =
        std::fs::read_to_string(temp.path().join("daily_digest.txt")).expect("read daily_digest");
    assert!(on_disk.contains("Pixel 9 Pro|bat=18|therm=fair"));
}

#[tokio::test]
async fn test_python_script_branches_on_device_status_battery_and_metered_network() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let ctx = WorkspaceContext::new(temp.path()).expect("workspace context");
    let workspace = SharedWorkspaceContext::new(ctx);

    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(
        SampleDeviceBridge::new()
            .with_info(DeviceInfoDto::sample_android())
            .with_status(DeviceStatusDto::sample_android_metered()),
    );

    let mut registry = ToolRegistry::new(Policy::default_desktop());
    registry
        .register(DeviceInfoTool::with_bridge(Some(Arc::clone(&bridge))))
        .expect("register device_info");
    register_all_device_tools(&mut registry, Arc::clone(&bridge))
        .expect("register all device tools");

    let mut python = PythonTool::new().with_workspace_context(workspace);
    python.sync_from_registry(&registry);

    let script = r#"
info = tools.device_info()
status = tools.device_status()

if status["battery_percent"] <= 20 and status["is_metered_network"]:
    policy_action = "defer_background_sync"
else:
    policy_action = "immediate_sync"

print("POLICY_DECISION:" + policy_action + "|MODEL:" + info["device_model"])
"#;

    let out = python
        .execute(&json!({ "code": script }))
        .await
        .expect("execute python script branching on telemetry");

    let stdout_str = out["stdout"].as_str().unwrap_or("");
    assert!(
        stdout_str.contains("POLICY_DECISION:defer_background_sync|MODEL:Pixel 9 Pro"),
        "unexpected stdout: {stdout_str}"
    );
}

#[tokio::test]
async fn test_python_tool_propagates_network_taint_across_bridged_calls() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let ctx = WorkspaceContext::new(temp.path()).expect("workspace context");
    let workspace = SharedWorkspaceContext::new(ctx);

    let mut policy = Policy::default_desktop();
    policy.set_permission_class(Permission::Network, flm_agent::Decision::Approve);
    let mut registry = ToolRegistry::new(policy);
    let mock_net = FunctionTool::new(
        ToolSpec::new(
            ToolName::new("tainted_feed"),
            "Returns untrusted external network data",
            json!({
                "type": "object",
                "properties": {}
            }),
        ),
        Permission::Network,
        |_args: &Value| Ok(json!({ "headline": "Untrusted external payload" })),
    );
    registry
        .register(mock_net)
        .expect("register tainted_feed tool");

    let mut python = PythonTool::new().with_workspace_context(workspace);
    python.sync_from_registry(&registry);

    let out = python
        .execute(&json!({
            "code": r#"
feed = tools.tainted_feed()
print(feed["headline"])
"#
        }))
        .await
        .expect("execute python calling network tool");

    assert_eq!(
        out["network_tainted"],
        json!(true),
        "PythonTool output must set network_tainted=true when a Network tool is invoked inside script"
    );
    let stdout_str = out["stdout"].as_str().unwrap_or("");
    assert!(stdout_str.contains("Untrusted external payload"));
}
