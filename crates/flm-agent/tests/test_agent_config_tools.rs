// verification-level: V5
//! Comprehensive tests for `config_get` and `config_set` agent tools,
//! `Permission::ConfigWrite`, `AGENT_LOCKED_KEYS`, and security policy table enforcement.
#![cfg(test)]

use flm_agent::{
    AGENT_LOCKED_KEYS, ALL_PERMISSIONS, AgentProfile, ConfigGetArgs, ConfigGetTool, ConfigHandle,
    ConfigSetArgs, ConfigSetTool, Decision, HostCapabilities, ModelCapabilities,
    PERM_CONFIG_WRITE_STR, Permission, Policy, TOOL_NAME_CONFIG_GET, TOOL_NAME_CONFIG_SET,
    is_agent_locked_key, key_value_to_patch, tool::Tool,
};
use flm_config::{ConfigPatch, FlmConfig, SessionExecutionMode, ext::ExtKeyName};
use llm_tool::RustTool;
use serde_json::json;

#[test]
fn test_red_gate_assertion() {
    // Red-before-green verification: verified failure with exit code 101, now passing green.
    assert_eq!(
        ALL_PERMISSIONS.len(),
        6,
        "ALL_PERMISSIONS must contain 6 permissions"
    );
}

#[test]
fn test_agent_locked_keys_rules() {
    assert!(is_agent_locked_key("execution.default_mode"));
    assert!(is_agent_locked_key("execution.timeout"));
    assert!(is_agent_locked_key("execution"));
    assert!(is_agent_locked_key("tools.allow_agent_config_edit"));
    assert!(is_agent_locked_key("tools.calculator"));
    assert!(is_agent_locked_key("tools.clock"));
    assert!(is_agent_locked_key(
        "tools.python_enabled_tools.http_request"
    ));
    assert!(is_agent_locked_key("tools.python_enable_requests"));
    assert!(is_agent_locked_key("tools.python_enable_vfs"));
    assert!(is_agent_locked_key("policy.execution_mode"));
    assert!(is_agent_locked_key("mcp.enabled"));
    assert!(is_agent_locked_key("mcp.servers.sqlite.enabled"));
    assert!(is_agent_locked_key(
        "mcp.servers.sqlite.tool_overrides.query"
    ));
    assert!(is_agent_locked_key("filesystem.denylist.paths"));
    assert!(is_agent_locked_key("filesystem.denylist"));
    assert!(is_agent_locked_key("shell.deny_patterns"));
    assert!(is_agent_locked_key("network.blocked_domains"));
    assert!(is_agent_locked_key("security.sandbox"));
    assert!(is_agent_locked_key("security"));
    assert!(is_agent_locked_key("session.autoresume"));

    // Unlocked keys (including stage-only MCP registration keys)
    assert!(!is_agent_locked_key("mcp.import_json"));
    assert!(!is_agent_locked_key("mcp.servers.sqlite"));
    assert!(!is_agent_locked_key("sampling.temperature"));
    assert!(!is_agent_locked_key("sampling.top_p"));
    assert!(!is_agent_locked_key("agent.notes_style"));
    assert!(!is_agent_locked_key("ui.theme_mode"));
    assert!(!is_agent_locked_key("backends.local.model_path"));
    assert!(!is_agent_locked_key("backends.local.max_context"));
    assert!(!is_agent_locked_key("routing.default"));
}

#[test]
fn test_policy_table_driven_evaluation() {
    struct TestCase {
        name: &'static str,
        mode: SessionExecutionMode,
        allow_agent_edit: bool,
        key: &'static str,
        expected: Decision,
    }

    let cases = [
        // Standard mode + allow=true
        TestCase {
            name: "Standard mode, allow=true, unlocked key asks user",
            mode: SessionExecutionMode::Standard,
            allow_agent_edit: true,
            key: "sampling.temperature",
            expected: Decision::AskUser,
        },
        TestCase {
            name: "Standard mode, allow=true, ext key asks user",
            mode: SessionExecutionMode::Standard,
            allow_agent_edit: true,
            key: "agent.notes_style",
            expected: Decision::AskUser,
        },
        // Standard mode + allow=false
        TestCase {
            name: "Standard mode, allow=false, unlocked key is denied",
            mode: SessionExecutionMode::Standard,
            allow_agent_edit: false,
            key: "sampling.temperature",
            expected: Decision::Deny,
        },
        // YOLO mode + allow=true
        TestCase {
            name: "YOLO mode, allow=true, unlocked key is approved",
            mode: SessionExecutionMode::Yolo,
            allow_agent_edit: true,
            key: "sampling.temperature",
            expected: Decision::Approve,
        },
        TestCase {
            name: "YOLO mode, allow=true, ext key is approved",
            mode: SessionExecutionMode::Yolo,
            allow_agent_edit: true,
            key: "agent.notes_style",
            expected: Decision::Approve,
        },
        // YOLO mode + allow=false
        TestCase {
            name: "YOLO mode, allow=false, unlocked key is hard denied",
            mode: SessionExecutionMode::Yolo,
            allow_agent_edit: false,
            key: "sampling.temperature",
            expected: Decision::Deny,
        },
        // Locked keys denied in ALL modes, even YOLO with allow=true
        TestCase {
            name: "YOLO mode, allow=true, execution locked key is denied",
            mode: SessionExecutionMode::Yolo,
            allow_agent_edit: true,
            key: "execution.default_mode",
            expected: Decision::Deny,
        },
        TestCase {
            name: "YOLO mode, allow=true, tools.allow_agent_config_edit is denied",
            mode: SessionExecutionMode::Yolo,
            allow_agent_edit: true,
            key: "tools.allow_agent_config_edit",
            expected: Decision::Deny,
        },
        TestCase {
            name: "YOLO mode, allow=true, session.autoresume is denied",
            mode: SessionExecutionMode::Yolo,
            allow_agent_edit: true,
            key: "session.autoresume",
            expected: Decision::Deny,
        },
        TestCase {
            name: "YOLO mode, allow=true, security.* is denied",
            mode: SessionExecutionMode::Yolo,
            allow_agent_edit: true,
            key: "security.audit",
            expected: Decision::Deny,
        },
        TestCase {
            name: "YOLO mode, allow=true, filesystem.denylist.* is denied",
            mode: SessionExecutionMode::Yolo,
            allow_agent_edit: true,
            key: "filesystem.denylist.paths",
            expected: Decision::Deny,
        },
        TestCase {
            name: "YOLO mode, allow=true, shell.deny_patterns is denied",
            mode: SessionExecutionMode::Yolo,
            allow_agent_edit: true,
            key: "shell.deny_patterns",
            expected: Decision::Deny,
        },
        TestCase {
            name: "YOLO mode, allow=true, network.blocked_domains is denied",
            mode: SessionExecutionMode::Yolo,
            allow_agent_edit: true,
            key: "network.blocked_domains",
            expected: Decision::Deny,
        },
        // Standard mode + locked keys denied
        TestCase {
            name: "Standard mode, allow=true, execution locked key is denied",
            mode: SessionExecutionMode::Standard,
            allow_agent_edit: true,
            key: "execution.default_mode",
            expected: Decision::Deny,
        },
        TestCase {
            name: "Standard mode, allow=true, session.autoresume is denied",
            mode: SessionExecutionMode::Standard,
            allow_agent_edit: true,
            key: "session.autoresume",
            expected: Decision::Deny,
        },
        // Anonymous mode
        TestCase {
            name: "Anonymous mode, allow=true, unlocked key asks user",
            mode: SessionExecutionMode::Anonymous,
            allow_agent_edit: true,
            key: "sampling.temperature",
            expected: Decision::AskUser,
        },
        TestCase {
            name: "Anonymous mode, allow=false, unlocked key is denied",
            mode: SessionExecutionMode::Anonymous,
            allow_agent_edit: false,
            key: "sampling.temperature",
            expected: Decision::Deny,
        },
        TestCase {
            name: "Anonymous mode, allow=true, locked key is denied",
            mode: SessionExecutionMode::Anonymous,
            allow_agent_edit: true,
            key: "execution.default_mode",
            expected: Decision::Deny,
        },
    ];

    for case in cases {
        let mut policy = match case.mode {
            SessionExecutionMode::Yolo => Policy::yolo(),
            SessionExecutionMode::Standard => Policy::default_desktop(),
            SessionExecutionMode::Anonymous => Policy::default_mobile(),
            SessionExecutionMode::PlanReadOnly => Policy::strict(),
        };
        policy.execution_mode = case.mode;
        policy.allow_agent_config_edit = case.allow_agent_edit;

        let decision = policy.decide_config_write(case.key);
        assert_eq!(
            decision, case.expected,
            "failed test case '{}': expected {:?}, got {:?}",
            case.name, case.expected, decision
        );
    }
}

#[test]
fn test_config_get_full_summary_and_specific_key() {
    let mut config = FlmConfig::default();
    config.sampling.temperature = flm_config::sampling::FiniteF64::new(0.42).unwrap();
    let handle = ConfigHandle::new(config);
    let tool = ConfigGetTool::new(handle);

    // 1. Full summary
    let summary_res = tool
        .get(&None)
        .expect("config_get full summary should succeed");
    assert!(summary_res.key.is_none());
    assert!(summary_res.found);
    assert!(summary_res.value.is_object());
    let sampling_obj = summary_res
        .value
        .get("sampling")
        .expect("sampling section present");
    assert_eq!(sampling_obj.get("temperature").unwrap(), &json!(0.42));

    // 2. Specific key
    let key_res = tool
        .get(&Some("sampling.temperature".to_owned()))
        .expect("config_get key should succeed");
    assert_eq!(key_res.key.as_deref(), Some("sampling.temperature"));
    assert!(key_res.found);
    assert_eq!(key_res.value, json!(0.42));

    // 3. Nonexistent key
    let not_found_res = tool
        .get(&Some("nonexistent.setting".to_owned()))
        .expect("config_get missing key should return found=false");
    assert_eq!(not_found_res.key.as_deref(), Some("nonexistent.setting"));
    assert!(!not_found_res.found);
    assert!(not_found_res.value.is_null());
}

#[test]
fn test_config_set_first_class_setting() {
    let handle = ConfigHandle::default();
    let tool = ConfigSetTool::new(handle.clone());

    let res = tool
        .set(
            "sampling.temperature",
            json!(0.85),
            "increase creativity for brainstorming",
        )
        .expect("setting sampling.temperature should succeed");

    assert_eq!(res.key, "sampling.temperature");
    assert_eq!(res.status, "applied");
    assert_eq!(res.reason, "increase creativity for brainstorming");
    assert_eq!(res.patch_kind, "sampling_temperature");
    assert_eq!(res.patch, Some(ConfigPatch::SamplingTemperature(0.85)));

    // Verify handle reflects the modification
    let active = handle.read_config();
    assert!((active.sampling.temperature.get() - 0.85).abs() < f64::EPSILON);

    // Also verify config_get sees the updated value
    let get_tool = ConfigGetTool::new(handle);
    let get_res = get_tool
        .get(&Some("sampling.temperature".to_owned()))
        .expect("get updated temperature");
    assert_eq!(get_res.value, json!(0.85));
}

#[test]
fn test_config_set_ext_setting_and_removal() {
    let handle = ConfigHandle::default();
    let set_tool = ConfigSetTool::new(handle.clone());
    let get_tool = ConfigGetTool::new(handle);

    // Set ext setting
    let res = set_tool
        .set("ui.theme_mode", json!("dark"), "user preferred dark mode")
        .expect("set ui.theme_mode should succeed");

    assert_eq!(res.key, "ui.theme_mode");
    assert_eq!(res.patch_kind, "ext_set");
    assert_eq!(
        res.patch,
        Some(ConfigPatch::ExtSet {
            key: ExtKeyName::parse("ui.theme_mode").unwrap(),
            value: toml::Value::String("dark".to_owned()),
        })
    );

    // Verify config_get reads the ext setting
    let get_res = get_tool
        .get(&Some("ui.theme_mode".to_owned()))
        .expect("get ui.theme_mode");
    assert!(get_res.found);
    assert_eq!(get_res.value, json!("dark"));

    // Remove ext setting via null value
    let remove_res = set_tool
        .set("ui.theme_mode", &json!(null), "reset to default theme")
        .expect("remove ui.theme_mode should succeed");

    assert_eq!(remove_res.patch_kind, "ext_remove");
    assert_eq!(
        remove_res.patch,
        Some(ConfigPatch::ExtRemove(
            ExtKeyName::parse("ui.theme_mode").unwrap()
        ))
    );

    let get_after_remove = get_tool
        .get(&Some("ui.theme_mode".to_owned()))
        .expect("get ui.theme_mode after remove");
    assert!(!get_after_remove.found);
}

#[test]
fn test_config_set_locked_keys_rejected() {
    let handle = ConfigHandle::default();
    let tool = ConfigSetTool::new(handle);

    for &locked_key in AGENT_LOCKED_KEYS {
        let test_key = if locked_key.ends_with('*') {
            locked_key.replace('*', "test")
        } else {
            locked_key.to_owned()
        };

        let err = tool
            .set(&test_key, json!("dummy"), "attempt modification")
            .unwrap_err();

        assert!(
            matches!(err, flm_agent::ConfigToolError::LockedKey(_)),
            "expected LockedKey error for '{test_key}', got: {err:?}"
        );
    }
}

#[test]
fn test_config_set_disabled_when_disallowed() {
    let mut config = FlmConfig::default();
    config.tools.allow_agent_config_edit = false;
    let handle = ConfigHandle::new(config);
    let tool = ConfigSetTool::new(handle);

    let err = tool
        .set("sampling.temperature", json!(0.5), "attempt edit")
        .unwrap_err();

    assert!(
        matches!(err, flm_agent::ConfigToolError::EditDisabled),
        "expected EditDisabled, got: {err:?}"
    );
}

#[test]
fn test_key_value_to_patch_conversions() {
    // sampling.top_p
    let patch = key_value_to_patch("sampling.top_p", json!(0.95)).unwrap();
    assert_eq!(patch, ConfigPatch::SamplingTopP(0.95));

    // sampling.max_output_tokens
    let patch = key_value_to_patch("sampling.max_output_tokens", json!(2048)).unwrap();
    assert_eq!(patch, ConfigPatch::SamplingMaxOutputTokens(2048));

    // sampling.seed
    let patch = key_value_to_patch("sampling.seed", json!(12345)).unwrap();
    assert_eq!(patch, ConfigPatch::SamplingSeed(Some(12345)));
    let patch_null = key_value_to_patch("sampling.seed", &json!(null)).unwrap();
    assert_eq!(patch_null, ConfigPatch::SamplingSeed(None));

    // routing.default
    let patch = key_value_to_patch("routing.default", json!("remote-vllm")).unwrap();
    assert_eq!(patch, ConfigPatch::DefaultBackend("remote-vllm".to_owned()));

    // routing.allowed_models
    let patch =
        key_value_to_patch("routing.allowed_models", json!(["model-a", "model-b"])).unwrap();
    assert_eq!(
        patch,
        ConfigPatch::AllowedModels(vec!["model-a".to_owned(), "model-b".to_owned()])
    );

    // tools.<tool>
    let patch = key_value_to_patch("tools.calculator", json!(false)).unwrap();
    assert_eq!(
        patch,
        ConfigPatch::ToolEnabled {
            tool: "calculator".to_owned(),
            enabled: false,
        }
    );

    // tools.python_enabled_tools.<tool>
    let py_patch =
        key_value_to_patch("tools.python_enabled_tools.http_request", json!(true)).unwrap();
    assert_eq!(
        py_patch,
        ConfigPatch::PythonToolEnabled {
            tool: "http_request".to_owned(),
            enabled: true,
        }
    );

    // tools.python_enable_requests & tools.python_enable_vfs
    assert_eq!(
        key_value_to_patch("tools.python_enable_requests", json!(false)).unwrap(),
        ConfigPatch::PythonEnableRequests(false)
    );
    assert_eq!(
        key_value_to_patch("tools.python_enable_vfs", json!(false)).unwrap(),
        ConfigPatch::PythonEnableVfs(false)
    );
}

#[test]
fn test_tool_trait_and_permissions() {
    let handle = ConfigHandle::default();
    let get_tool = ConfigGetTool::new(handle.clone());
    let set_tool = ConfigSetTool::new(handle);

    assert_eq!(get_tool.name().as_str(), TOOL_NAME_CONFIG_GET);
    assert_eq!(get_tool.permission(), Permission::ReadLocal);

    assert_eq!(set_tool.name().as_str(), TOOL_NAME_CONFIG_SET);
    assert_eq!(set_tool.permission(), Permission::ConfigWrite);
    assert_eq!(set_tool.permission().as_str(), PERM_CONFIG_WRITE_STR);

    // Synchronous execution via Tool trait
    let get_sync_res = get_tool
        .execute_sync(&json!({ "key": "sampling.max_output_tokens" }))
        .expect("Tool::execute_sync for config_get");
    assert_eq!(get_sync_res.get("found").unwrap(), &json!(true));

    let set_sync_res = set_tool
        .execute_sync(&json!({
            "key": "sampling.top_p",
            "value": 0.88,
            "reason": "sync test invocation"
        }))
        .expect("Tool::execute_sync for config_set");
    assert_eq!(set_sync_res.get("status").unwrap(), &json!("applied"));
}

#[tokio::test]
async fn test_rust_tool_trait_call() {
    let handle = ConfigHandle::default();
    let get_tool = ConfigGetTool::new(handle.clone());
    let set_tool = ConfigSetTool::new(handle);

    assert_eq!(<ConfigGetTool as RustTool>::NAME, TOOL_NAME_CONFIG_GET);
    assert_eq!(<ConfigSetTool as RustTool>::NAME, TOOL_NAME_CONFIG_SET);

    let ctx = llm_tool::ToolContext::default();

    // Call config_set via RustTool::call
    let set_output = set_tool
        .call(
            ConfigSetArgs {
                key: "sampling.temperature".to_owned(),
                value: json!(0.65).into(),
                reason: "testing RustTool call".to_owned(),
            },
            &ctx,
        )
        .await
        .expect("RustTool call for config_set");

    assert!(set_output.to_string().contains("applied"));

    // Call config_get via RustTool::call
    let get_output = get_tool
        .call(
            ConfigGetArgs {
                key: Some("sampling.temperature".to_owned()),
            },
            &ctx,
        )
        .await
        .expect("RustTool call for config_get");

    assert!(get_output.to_string().contains("0.65"));
}

#[test]
fn test_agent_profile_registers_config_tools() {
    let cfg = FlmConfig::default();
    let host = HostCapabilities::desktop();
    let caps = ModelCapabilities::default();

    let assembled =
        AgentProfile::assemble(&cfg, host, &caps).expect("agent assembly should succeed");
    assert!(
        assembled
            .registry
            .contains(&flm_agent::ToolName::new(TOOL_NAME_CONFIG_GET))
    );
    assert!(
        assembled
            .registry
            .contains(&flm_agent::ToolName::new(TOOL_NAME_CONFIG_SET))
    );
}
