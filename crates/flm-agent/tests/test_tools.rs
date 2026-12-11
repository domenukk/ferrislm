// verification-level: V5
//! Comprehensive test suite for Flm agent tools, permissions, policy, and registry.
#![cfg(test)]

use std::time::Duration;

use flm_agent::{
    ALL_PERMISSIONS, ApprovalId, AsyncFunctionTool, ConversationGrants, ConversationId,
    DEFAULT_TOOL_TIMEOUT, Decision, FunctionTool, MessageId, PERM_CONFIG_WRITE_STR,
    PERM_DANGEROUS_STR, PERM_NETWORK_STR, PERM_PURE_STR, PERM_READ_LOCAL_STR, PERM_WRITE_LOCAL_STR,
    Permission, Policy, PolicyError, RegistryError, TOOL_ARGS_MAX_BYTES, TOOL_ERR_INVALID_ARGS,
    TOOL_ERR_PERMISSION_DENIED, TOOL_ERR_TIMEOUT, TOOL_ERR_TOO_LARGE, TOOL_ERR_UNKNOWN_TOOL,
    TOOL_NAME_MAX_LEN, TOOL_NAME_MIN_LEN, TOOL_RESULT_MAX_BYTES, TokenCount, Tool, ToolCallId,
    ToolCallRequest, ToolError, ToolName, ToolRegistry, ToolSpec, TurnId, is_valid_tool_name,
};
use serde_json::json;

#[test]
fn test_tool_name_validation() {
    assert!(is_valid_tool_name("calculator"));
    assert!(is_valid_tool_name("file_read"));
    assert!(is_valid_tool_name("http_fetch"));
    assert!(is_valid_tool_name("tool_123_abc"));
    assert!(is_valid_tool_name("a"));

    // Invalid tool names
    assert!(!is_valid_tool_name(""));
    assert!(!is_valid_tool_name("1tool"));
    assert!(!is_valid_tool_name("_tool"));
    assert!(!is_valid_tool_name("Tool"));
    assert!(!is_valid_tool_name("tool-hyphen"));
    assert!(!is_valid_tool_name("tool name"));
    assert!(!is_valid_tool_name("tool.dot"));

    let long_valid = "a".repeat(TOOL_NAME_MAX_LEN);
    assert_eq!(long_valid.len(), 64);
    assert!(is_valid_tool_name(&long_valid));

    let too_long = "a".repeat(TOOL_NAME_MAX_LEN + 1);
    assert_eq!(too_long.len(), 65);
    assert!(!is_valid_tool_name(&too_long));

    assert_eq!(TOOL_NAME_MIN_LEN, 1);
    assert_eq!(TOOL_NAME_MAX_LEN, 64);

    let valid_name = ToolName::try_new("calc");
    let Ok(unwrapped_name) = valid_name else {
        panic!("unexpected error parsing valid tool name");
    };
    assert_eq!(unwrapped_name.as_str(), "calc");
    assert_eq!(format!("{unwrapped_name}"), "calc");
    assert_eq!(&*unwrapped_name, "calc");

    let invalid_name = ToolName::try_new("123bad");
    assert!(invalid_name.is_err());
}

#[test]
fn test_permission_properties() {
    assert_eq!(PERM_PURE_STR, "pure");
    assert_eq!(PERM_READ_LOCAL_STR, "read_local");
    assert_eq!(PERM_WRITE_LOCAL_STR, "write_local");
    assert_eq!(PERM_NETWORK_STR, "network");
    assert_eq!(PERM_DANGEROUS_STR, "dangerous");
    assert_eq!(PERM_CONFIG_WRITE_STR, "config_write");

    assert_eq!(ALL_PERMISSIONS.len(), 6);

    assert!(Permission::Pure.is_pure());
    assert!(!Permission::Pure.is_dangerous());
    assert!(!Permission::Pure.is_network());
    assert!(!Permission::Pure.is_local_io());
    assert!(!Permission::Pure.is_config_write());
    assert_eq!(Permission::Pure.as_str(), "pure");
    assert_eq!(format!("{}", Permission::Pure), "pure");

    assert!(Permission::ReadLocal.is_local_io());
    assert!(Permission::WriteLocal.is_local_io());
    assert!(Permission::Network.is_network());
    assert!(Permission::Dangerous.is_dangerous());
    assert!(Permission::ConfigWrite.is_config_write());
    assert_eq!(Permission::ConfigWrite.as_str(), "config_write");
}

#[test]
fn test_decision_properties() {
    assert!(Decision::Approve.is_approved());
    assert!(!Decision::Approve.requires_user());
    assert!(!Decision::Approve.is_denied());
    assert_eq!(Decision::Approve.as_str(), "approve");
    assert_eq!(format!("{}", Decision::Approve), "approve");

    assert!(Decision::AskUser.requires_user());
    assert!(!Decision::AskUser.is_approved());
    assert!(!Decision::AskUser.is_denied());
    assert_eq!(Decision::AskUser.as_str(), "ask_user");
    assert_eq!(format!("{}", Decision::AskUser), "ask_user");

    assert!(Decision::Deny.is_denied());
    assert!(!Decision::Deny.is_approved());
    assert!(!Decision::Deny.requires_user());
    assert_eq!(Decision::Deny.as_str(), "deny");
    assert_eq!(format!("{}", Decision::Deny), "deny");
}

fn make_calc_tool() -> FunctionTool<
    impl Fn(&serde_json::Value) -> Result<serde_json::Value, ToolError> + Send + Sync + 'static,
> {
    let schema = json!({
        "type": "object",
        "properties": {
            "a": { "type": "number" },
            "b": { "type": "number" },
            "op": { "type": "string", "enum": ["add", "multiply"] }
        },
        "required": ["a", "b", "op"],
        "additionalProperties": false
    });

    let spec = ToolSpec::new(
        ToolName::new("calculator"),
        "Perform arithmetic operations",
        schema,
    );

    FunctionTool::new(spec, Permission::Pure, |args| {
        let a = args
            .get("a")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| ToolError::InvalidArgs {
                name: ToolName::new("calculator"),
                reason: "missing field a".to_owned(),
            })?;
        let b = args
            .get("b")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| ToolError::InvalidArgs {
                name: ToolName::new("calculator"),
                reason: "missing field b".to_owned(),
            })?;
        let op = args
            .get("op")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ToolError::InvalidArgs {
                name: ToolName::new("calculator"),
                reason: "missing field op".to_owned(),
            })?;

        let result = match op {
            "add" => a + b,
            "multiply" => a * b,
            _ => {
                return Err(ToolError::InvalidArgs {
                    name: ToolName::new("calculator"),
                    reason: "unknown operation".to_owned(),
                });
            }
        };

        Ok(json!({ "result": result }))
    })
}

#[tokio::test]
async fn test_pure_tool_synchronous_and_async_dispatch() {
    let mut registry = ToolRegistry::with_default_policy();
    let reg_res = registry.register(make_calc_tool());
    assert!(reg_res.is_ok());

    assert_eq!(registry.len(), 1);
    assert!(registry.contains(&ToolName::new("calculator")));

    // 1. Sync dispatch
    let valid_args = json!({ "a": 12.0, "b": 3.0, "op": "add" });
    let sync_res = registry.dispatch_sync(&ToolName::new("calculator"), &valid_args, None);
    let Ok(sync_val) = sync_res else {
        panic!("unexpected sync dispatch failure");
    };
    assert_eq!(sync_val, json!({ "result": 15.0 }));

    // 2. Async dispatch
    let mult_args = json!({ "a": 4.0, "b": 7.0, "op": "multiply" });
    let async_res = registry
        .dispatch(&ToolName::new("calculator"), &mult_args, None)
        .await;
    let Ok(async_val) = async_res else {
        panic!("unexpected async dispatch failure");
    };
    assert_eq!(async_val, json!({ "result": 28.0 }));
}

fn make_shell_tool() -> FunctionTool<
    impl Fn(&serde_json::Value) -> Result<serde_json::Value, ToolError> + Send + Sync + 'static,
> {
    let shell_spec = ToolSpec::new(
        ToolName::new("shell"),
        "Run shell commands",
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string" }
            },
            "required": ["command"]
        }),
    );

    FunctionTool::new(shell_spec, Permission::Dangerous, |args| {
        let cmd = args
            .get("command")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ToolError::InvalidArgs {
                name: ToolName::new("shell"),
                reason: "missing command".to_owned(),
            })?;
        Ok(json!({ "stdout": format!("executed: {cmd}") }))
    })
}

#[tokio::test]
async fn test_dangerous_tool_desktop_policy() {
    let mut desktop_registry = ToolRegistry::with_default_policy();
    let reg_res = desktop_registry.register(make_shell_tool());
    assert!(reg_res.is_ok());

    let perm_decision = desktop_registry.check_permission(&ToolName::new("shell"), None);
    assert_eq!(perm_decision, Ok(Decision::AskUser));

    let args = json!({ "command": "echo hello" });

    // Ordinary dispatch should fail with PermissionDenied because it requires user approval
    let denied_res = desktop_registry
        .dispatch(&ToolName::new("shell"), &args, None)
        .await;
    let Err(err) = denied_res else {
        panic!("expected denial for unapproved dangerous tool invocation");
    };
    assert_eq!(err.code(), TOOL_ERR_PERMISSION_DENIED);

    // Explicitly authorized dispatch succeeds
    let authorized_res = desktop_registry
        .dispatch_authorized(&ToolName::new("shell"), &args)
        .await;
    let Ok(auth_val) = authorized_res else {
        panic!("unexpected failure on authorized dispatch");
    };
    assert_eq!(auth_val, json!({ "stdout": "executed: echo hello" }));
}

#[tokio::test]
async fn test_dangerous_tool_mobile_policy() {
    let mut mobile_registry = ToolRegistry::with_mobile_policy();
    let reg_mobile_res = mobile_registry.register(make_shell_tool());
    assert!(reg_mobile_res.is_ok());

    let mobile_decision = mobile_registry.check_permission(&ToolName::new("shell"), None);
    assert_eq!(mobile_decision, Ok(Decision::Deny));

    let args = json!({ "command": "echo hello" });
    let mobile_dispatch_res = mobile_registry
        .dispatch(&ToolName::new("shell"), &args, None)
        .await;
    assert!(mobile_dispatch_res.is_err());

    let mobile_auth_res = mobile_registry
        .dispatch_authorized(&ToolName::new("shell"), &args)
        .await;
    assert!(mobile_auth_res.is_err());
}

#[test]
fn test_dangerous_cannot_be_granted_or_remembered() {
    let mut grants = ConversationGrants::new();
    let conv = ConversationId::new("conv_123");
    let tool = ToolName::new("shell");

    let grant_res = grants.grant(conv.clone(), tool.clone(), Permission::Dangerous);
    assert_eq!(
        grant_res,
        Err(PolicyError::DangerousCannotBeGranted(Permission::Dangerous))
    );
    assert!(!grants.has_grant(&conv, &tool, Permission::Dangerous));

    let mut policy = Policy::default_desktop();
    let policy_grant_res =
        policy.grant_for_conversation(conv.clone(), tool.clone(), Permission::Dangerous);
    assert_eq!(
        policy_grant_res,
        Err(PolicyError::DangerousCannotBeGranted(Permission::Dangerous))
    );
    assert_eq!(
        policy.decide(&tool, Permission::Dangerous, Some(&conv)),
        Decision::AskUser
    );

    // Even if an override claims Approve on a Dangerous tool, policy downgrades to AskUser
    let prev_override = policy.set_override(tool.clone(), Decision::Approve);
    assert_eq!(prev_override, None);
    assert_eq!(
        policy.decide(&tool, Permission::Dangerous, Some(&conv)),
        Decision::AskUser
    );
}

fn make_fetch_mock_tool() -> FunctionTool<
    impl Fn(&serde_json::Value) -> Result<serde_json::Value, ToolError> + Send + Sync + 'static,
> {
    let fetch_spec = ToolSpec::new(
        ToolName::new("http_fetch"),
        "Fetch remote URL",
        json!({
            "type": "object",
            "properties": {
                "url": { "type": "string" }
            },
            "required": ["url"]
        }),
    );

    FunctionTool::new(fetch_spec, Permission::Network, |args| {
        let url = args
            .get("url")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ToolError::InvalidArgs {
                name: ToolName::new("http_fetch"),
                reason: "missing url".to_owned(),
            })?;
        Ok(json!({ "status": 200, "url": url }))
    })
}

#[tokio::test]
async fn test_conversation_scoped_grants() {
    let mut registry = ToolRegistry::with_default_policy();
    let reg_res = registry.register(make_fetch_mock_tool());
    assert!(reg_res.is_ok());

    let conv_a = ConversationId::new("conv_alpha");
    let conv_b = ConversationId::new("conv_beta");
    let tool_name = ToolName::new("http_fetch");

    // Network is AskUser by default
    assert_eq!(
        registry.check_permission(&tool_name, Some(&conv_a)),
        Ok(Decision::AskUser)
    );
    assert_eq!(
        registry.check_permission(&tool_name, Some(&conv_b)),
        Ok(Decision::AskUser)
    );

    // Grant for conv_a
    let grant_res =
        registry.grant_for_conversation(conv_a.clone(), tool_name.clone(), Permission::Network);
    assert_eq!(grant_res, Ok(true));

    // conv_a is now approved
    assert_eq!(
        registry.check_permission(&tool_name, Some(&conv_a)),
        Ok(Decision::Approve)
    );
    // conv_b is still AskUser
    assert_eq!(
        registry.check_permission(&tool_name, Some(&conv_b)),
        Ok(Decision::AskUser)
    );
    // Unscoped request is still AskUser
    assert_eq!(
        registry.check_permission(&tool_name, None),
        Ok(Decision::AskUser)
    );

    let args = json!({ "url": "https://example.com" });

    // Dispatch with conv_a succeeds
    let first_req =
        ToolCallRequest::new(tool_name.clone(), args.clone()).with_conversation(conv_a.clone());
    let first_outcome = registry.dispatch_request(&first_req).await;
    assert!(first_outcome.is_ok());

    // Dispatch with conv_b fails
    let second_req = ToolCallRequest::new(tool_name.clone(), args).with_conversation(conv_b);
    let second_outcome = registry.dispatch_request(&second_req).await;
    assert!(second_outcome.is_err());

    // Revoke conv_a grant
    let revoked =
        registry
            .policy_mut()
            .revoke_conversation_grant(&conv_a, &tool_name, Permission::Network);
    assert!(revoked);

    assert_eq!(
        registry.check_permission(&tool_name, Some(&conv_a)),
        Ok(Decision::AskUser)
    );
}

#[test]
fn test_per_tool_overrides() {
    let mut policy = Policy::default_desktop();
    let tool_pure = ToolName::new("custom_pure");
    let tool_net = ToolName::new("custom_net");

    // Default decisions
    assert_eq!(
        policy.decide(&tool_pure, Permission::Pure, None),
        Decision::Approve
    );
    assert_eq!(
        policy.decide(&tool_net, Permission::Network, None),
        Decision::AskUser
    );

    // Override pure tool to Deny
    let prev = policy.set_override(tool_pure.clone(), Decision::Deny);
    assert_eq!(prev, None);
    assert_eq!(
        policy.decide(&tool_pure, Permission::Pure, None),
        Decision::Deny
    );

    // Override network tool to Approve
    let prev_net = policy.set_override(tool_net.clone(), Decision::Approve);
    assert_eq!(prev_net, None);
    assert_eq!(
        policy.decide(&tool_net, Permission::Network, None),
        Decision::Approve
    );

    // Query override
    assert_eq!(policy.get_override(&tool_pure), Some(Decision::Deny));
    assert_eq!(policy.get_override(&tool_net), Some(Decision::Approve));

    // Remove override
    let removed = policy.remove_override(&tool_pure);
    assert_eq!(removed, Some(Decision::Deny));
    assert_eq!(
        policy.decide(&tool_pure, Permission::Pure, None),
        Decision::Approve
    );
}

#[test]
fn test_schema_argument_validation() {
    let spec = ToolSpec::new(
        ToolName::new("test_schema"),
        "Test schema validation",
        json!({
            "type": "object",
            "properties": {
                "name": { "type": "string" },
                "age": { "type": "integer" },
                "active": { "type": "boolean" },
                "tags": { "type": "array" },
                "role": { "type": "string", "enum": ["admin", "user"] }
            },
            "required": ["name", "age", "role"],
            "additionalProperties": false
        }),
    );

    // Valid arguments
    let valid_args = json!({
        "name": "Alice",
        "age": 30,
        "role": "admin"
    });
    assert!(spec.validate_args(&valid_args).is_ok());

    // Non-object
    let non_obj = json!("just a string");
    let err_non_obj = spec.validate_args(&non_obj);
    assert!(err_non_obj.is_err());

    // Missing required field
    let missing_field = json!({
        "name": "Alice",
        "age": 30
    });
    let err_missing = spec.validate_args(&missing_field);
    let Err(err_val) = err_missing else {
        panic!("expected error for missing field");
    };
    assert_eq!(err_val.code(), TOOL_ERR_INVALID_ARGS);

    // Type mismatch (string instead of integer)
    let type_mismatch = json!({
        "name": "Alice",
        "age": "thirty",
        "role": "admin"
    });
    assert!(spec.validate_args(&type_mismatch).is_err());

    // Enum constraint violation
    let invalid_enum = json!({
        "name": "Alice",
        "age": 30,
        "role": "superadmin"
    });
    assert!(spec.validate_args(&invalid_enum).is_err());

    // Additional properties disallowed
    let extra_prop = json!({
        "name": "Alice",
        "age": 30,
        "role": "admin",
        "unexpected": true
    });
    assert!(spec.validate_args(&extra_prop).is_err());
}

#[tokio::test]
async fn test_argument_and_result_size_caps() {
    let spec = ToolSpec::new(
        ToolName::new("large_io"),
        "Test size limits",
        ToolSpec::empty_parameters(),
    );

    let large_tool = FunctionTool::new(spec, Permission::Pure, |args| {
        let echo = args.get("echo").cloned().unwrap_or_else(|| json!("ok"));
        Ok(echo)
    });

    let mut registry = ToolRegistry::with_default_policy();
    let reg_res = registry.register(large_tool);
    assert!(reg_res.is_ok());

    // Argument size exceeds limit (8 KiB)
    let big_string = "x".repeat(TOOL_ARGS_MAX_BYTES + 100);
    let huge_args = json!({ "payload": big_string });

    let arg_too_large_res = registry
        .dispatch(&ToolName::new("large_io"), &huge_args, None)
        .await;
    let Err(err_arg) = arg_too_large_res else {
        panic!("expected too large error for arguments");
    };
    assert_eq!(err_arg.code(), TOOL_ERR_TOO_LARGE);

    // Result size exceeds limit (32 KiB)
    let spec2 = ToolSpec::new(
        ToolName::new("huge_result"),
        "Return huge result",
        ToolSpec::empty_parameters(),
    );
    let huge_res_tool = FunctionTool::new(spec2, Permission::Pure, |_args| {
        let giant_str = "y".repeat(TOOL_RESULT_MAX_BYTES + 500);
        Ok(json!({ "content": giant_str }))
    });
    let reg_res2 = registry.register(huge_res_tool);
    assert!(reg_res2.is_ok());

    let res_too_large = registry
        .dispatch(&ToolName::new("huge_result"), &json!({}), None)
        .await;
    let Err(err_res) = res_too_large else {
        panic!("expected too large error for result");
    };
    assert_eq!(err_res.code(), TOOL_ERR_TOO_LARGE);
}

#[tokio::test]
async fn test_async_tool_timeout() {
    let spec = ToolSpec::new(
        ToolName::new("slow_tool"),
        "Tool that sleeps longer than timeout",
        ToolSpec::empty_parameters(),
    );

    let slow_tool = AsyncFunctionTool::new(spec, Permission::Pure, |_args| {
        Box::pin(async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            Ok(json!({ "done": true }))
        })
    })
    .with_timeout(Duration::from_millis(50));

    let mut registry = ToolRegistry::with_default_policy();
    let reg_res = registry.register(slow_tool);
    assert!(reg_res.is_ok());

    let timeout_res = registry
        .dispatch(&ToolName::new("slow_tool"), &json!({}), None)
        .await;
    let Err(err) = timeout_res else {
        panic!("expected timeout error");
    };
    assert_eq!(err.code(), TOOL_ERR_TIMEOUT);
    assert!(err.is_retryable());
}

#[tokio::test]
async fn test_registry_management_and_errors() {
    let mut registry = ToolRegistry::with_default_policy();
    assert!(registry.is_empty());
    assert_eq!(registry.len(), 0);

    let spec = ToolSpec::new(
        ToolName::new("test_tool"),
        "A test tool",
        ToolSpec::empty_parameters(),
    );
    let tool = FunctionTool::new(spec, Permission::Pure, |_args| Ok(json!({})));

    let reg_res = registry.register(tool);
    assert!(reg_res.is_ok());
    assert_eq!(registry.len(), 1);
    assert!(!registry.is_empty());

    // Duplicate registration error
    let spec_dup = ToolSpec::new(
        ToolName::new("test_tool"),
        "Duplicate",
        ToolSpec::empty_parameters(),
    );
    let dup_tool = FunctionTool::new(spec_dup, Permission::Pure, |_args| Ok(json!({})));
    let dup_res = registry.register(dup_tool);
    assert_eq!(
        dup_res,
        Err(RegistryError::DuplicateTool(ToolName::new("test_tool")))
    );

    // Invalid tool name error
    let spec_invalid = ToolSpec::new(
        ToolName::new("123_invalid"),
        "Invalid name",
        ToolSpec::empty_parameters(),
    );
    let invalid_tool = FunctionTool::new(spec_invalid, Permission::Pure, |_args| Ok(json!({})));
    let inv_res = registry.register(invalid_tool);
    assert!(matches!(
        inv_res,
        Err(RegistryError::InvalidToolName { .. })
    ));

    // Unknown tool dispatch
    let unk_res = registry
        .dispatch(&ToolName::new("non_existent"), &json!({}), None)
        .await;
    assert!(matches!(unk_res, Err(ToolError::UnknownTool { .. })));

    // Unregister tool
    let unregistered = registry.unregister(&ToolName::new("test_tool"));
    assert!(unregistered.is_some());
    assert!(registry.is_empty());
}

#[test]
fn test_error_taxonomy_and_retryability() {
    let tname = ToolName::new("tool_err");

    let err_unknown = ToolError::UnknownTool {
        name: tname.clone(),
    };
    assert_eq!(err_unknown.code(), TOOL_ERR_UNKNOWN_TOOL);
    assert!(!err_unknown.is_retryable());

    let err_invalid = ToolError::InvalidArgs {
        name: tname.clone(),
        reason: "bad".to_owned(),
    };
    assert_eq!(err_invalid.code(), TOOL_ERR_INVALID_ARGS);
    assert!(err_invalid.is_retryable());

    let err_perm = ToolError::PermissionDenied {
        name: tname.clone(),
        permission: Permission::Network,
        reason: "denied".to_owned(),
    };
    assert_eq!(err_perm.code(), TOOL_ERR_PERMISSION_DENIED);
    assert!(!err_perm.is_retryable());

    let err_timeout = ToolError::Timeout {
        name: tname.clone(),
        timeout_ms: 1000,
    };
    assert_eq!(err_timeout.code(), TOOL_ERR_TIMEOUT);
    assert!(err_timeout.is_retryable());

    let json_val = err_timeout.to_json_value();
    assert_eq!(json_val["code"], "timeout");
    assert_eq!(json_val["retryable"], true);

    let err_too_large = ToolError::TooLarge {
        name: tname.clone(),
        detail: "too big".to_owned(),
    };
    assert!(err_too_large.is_retryable());

    let err_unavail = ToolError::Unavailable {
        name: tname,
        detail: "down".to_owned(),
    };
    assert!(err_unavail.is_retryable());
}

#[test]
fn test_policy_presets() {
    let desktop = Policy::default_desktop();
    assert!(desktop.auto_approve.contains(&Permission::Pure));
    assert!(desktop.auto_approve.contains(&Permission::ReadLocal));
    assert!(desktop.ask.contains(&Permission::WriteLocal));
    assert!(desktop.ask.contains(&Permission::Network));
    assert!(desktop.ask.contains(&Permission::Dangerous));
    assert!(desktop.deny.is_empty());

    let mobile = Policy::default_mobile();
    assert!(mobile.auto_approve.contains(&Permission::Pure));
    assert!(mobile.ask.contains(&Permission::ReadLocal));
    assert!(mobile.ask.contains(&Permission::WriteLocal));
    assert!(mobile.ask.contains(&Permission::Network));
    assert!(mobile.deny.contains(&Permission::Dangerous));

    let strict = Policy::strict();
    assert!(strict.auto_approve.contains(&Permission::Pure));
    assert!(strict.ask.contains(&Permission::ReadLocal));
    assert!(strict.deny.contains(&Permission::WriteLocal));
    assert!(strict.deny.contains(&Permission::Network));
    assert!(strict.deny.contains(&Permission::Dangerous));

    let permissive = Policy::permissive();
    assert!(permissive.auto_approve.contains(&Permission::Pure));
    assert!(permissive.auto_approve.contains(&Permission::ReadLocal));
    assert!(permissive.auto_approve.contains(&Permission::WriteLocal));
    assert!(permissive.auto_approve.contains(&Permission::Network));
    assert!(permissive.ask.contains(&Permission::Dangerous));
}

#[test]
fn test_tool_trait_defaults() {
    #[derive(Debug)]
    struct CustomTool {
        spec: ToolSpec,
    }

    impl Tool for CustomTool {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }

        fn permission(&self) -> Permission {
            Permission::Pure
        }
    }

    let ct = CustomTool {
        spec: ToolSpec::new(
            ToolName::new("custom_tool"),
            "Custom description",
            ToolSpec::empty_parameters(),
        ),
    };

    assert_eq!(ct.name().as_str(), "custom_tool");
    assert_eq!(ct.description(), "Custom description");
    assert_eq!(ct.timeout(), DEFAULT_TOOL_TIMEOUT);
}

#[test]
fn test_newtypes_and_ids() {
    let turn_id = TurnId::new("turn_1");
    assert_eq!(turn_id.as_str(), "turn_1");
    assert_eq!(format!("{turn_id}"), "turn_1");

    let call_id = ToolCallId::new("call_1");
    assert_eq!(call_id.as_str(), "call_1");
    assert_eq!(format!("{call_id}"), "call_1");

    let msg_id = MessageId::new("msg_1");
    assert_eq!(msg_id.as_str(), "msg_1");
    assert_eq!(format!("{msg_id}"), "msg_1");

    let app_id = ApprovalId::new("app_1");
    assert_eq!(app_id.as_str(), "app_1");
    assert_eq!(format!("{app_id}"), "app_1");

    let conv_id = ConversationId::new("conv_1");
    assert_eq!(conv_id.as_str(), "conv_1");
    assert_eq!(format!("{conv_id}"), "conv_1");
    assert_eq!(&*conv_id, "conv_1");

    let tok_count = TokenCount::new(42);
    assert_eq!(tok_count.get(), 42);
    assert_eq!(format!("{tok_count}"), "42");
}
