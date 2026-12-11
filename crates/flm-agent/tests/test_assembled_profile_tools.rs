// verification-level: V8
#![forbid(unsafe_code)]
//! Integration tests for `L73.A.3`:
//! Verifies that `AgentProfile::assemble` and `ToolRegistry::with_builtins` wire all
//! standard built-in tools with valid JSON schemas and that `memory_put` requires both `key` and `value`.
#![cfg(test)]

use flm_agent::{
    AgentProfile, FlmConfig, HostCapabilities, ModelCapabilities, Policy, TokenCount, ToolName,
    ToolRegistry,
};

const EXPECTED_CORE_AND_NETWORK_TOOLS: &[&str] = &[
    "clock",
    "calculator",
    "random",
    "device_info",
    "battery",
    "ask_question",
    "schedule",
    "manage_tasks",
    "report_to_parent",
    "memory_get",
    "memory_put",
    "conversation_search",
    "bookmark_add",
    "bookmark_remove",
    "bookmark_list",
    "config_get",
    "config_set",
    "file_read",
    "file_write",
    "edit_file",
    "list_dir",
    "search_files",
    "http_request",
    "wikipedia",
    "web_search",
    "spawn_subagent",
    "python",
];

#[test]
fn test_assembled_profile_exposes_all_builtin_tools_and_valid_schemas() {
    let cfg = FlmConfig::default();
    let host = HostCapabilities::desktop();
    let caps = ModelCapabilities::local_default(TokenCount::new(8192));

    let assembled = AgentProfile::assemble(&cfg, host, &caps).expect("assemble desktop agent");

    for &tool_name in EXPECTED_CORE_AND_NETWORK_TOOLS {
        let tool = assembled
            .registry
            .get(&ToolName::new(tool_name))
            .unwrap_or_else(|| {
                panic!("AgentProfile::assemble missing expected built-in tool '{tool_name}'")
            });
        let spec = tool.spec();
        assert_eq!(spec.name.as_str(), tool_name);
        assert!(
            !spec.description.trim().is_empty(),
            "tool '{tool_name}' description must not be empty"
        );
        assert!(
            spec.parameters.is_object(),
            "tool '{tool_name}' parameters schema must be a JSON object"
        );
    }

    // Verify memory_put schema requires both `key` and `value`
    let mem_put = assembled
        .registry
        .get(&ToolName::new("memory_put"))
        .expect("memory_put tool must be registered");
    let put_schema = &mem_put.spec().parameters;
    let props = put_schema["properties"]
        .as_object()
        .expect("memory_put schema must have properties object");
    assert!(
        props.contains_key("key"),
        "memory_put schema must define 'key' property"
    );
    assert!(
        props.contains_key("value"),
        "memory_put schema must define 'value' property"
    );

    let required = put_schema["required"]
        .as_array()
        .expect("memory_put schema must have required array");
    assert!(
        required.contains(&serde_json::Value::String("key".to_owned())),
        "memory_put must require 'key'"
    );
    assert!(
        required.contains(&serde_json::Value::String("value".to_owned())),
        "memory_put must require 'value'"
    );
}

#[test]
fn test_registry_with_builtins_includes_report_to_parent_and_web_fetch() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    for &tool_name in &[
        "python",
        "schedule",
        "manage_tasks",
        "ask_question",
        "http_request",
        "wikipedia",
        "web_fetch",
        "report_to_parent",
        "memory_put",
    ] {
        assert!(
            registry.contains(&ToolName::new(tool_name)),
            "ToolRegistry::with_builtins must register '{tool_name}'"
        );
    }
    assert!(
        registry.contains(&ToolName::new("device_status")),
        "ToolRegistry::with_builtins must register 'device_status' backed by SystemHostDeviceBridge (L85.D.1)"
    );
}
