// verification-level: V5
//! `Policy::from_flm_config` mode mapping and `ToolRegistry::with_builtins_and_config`
//! honouring `[policy]` / `[tools]` (`L84.A.4`).
//!
//! - Pins the per-`SessionExecutionMode` permission-class mapping, including the
//!   `Anonymous` / `PlanReadOnly` floor being at least as strict as `Policy::default_mobile`.
//! - Proves `[policy] network = "deny"` makes a registry built from the config deny a `Network`
//!   tool, and `[tools].enabled_tools` disables a built-in without any extra call.
#![cfg(test)]

use flm_agent::{
    Permission, Policy, ToolRegistry,
    policy::{Decision, tighten},
    tool::ToolError,
    types::ToolName,
};
use flm_config::{FlmConfig, SessionExecutionMode};

/// A built-in `Permission::Network` tool registered on every non-wasm host.
const NETWORK_TOOL: &str = "http_fetch";
/// A built-in `Permission::Pure` tool.
const PURE_TOOL: &str = "calculator";
/// Placeholder tool name for class-level decisions (no per-tool override involved).
const ANY_TOOL: &str = "any_tool";

/// Every permission class covered by `[policy]` (`ConfigWrite` is governed separately).
const CLASSES: [Permission; 5] = [
    Permission::Pure,
    Permission::ReadLocal,
    Permission::WriteLocal,
    Permission::Network,
    Permission::Dangerous,
];

fn class_decision(policy: &Policy, permission: Permission) -> Decision {
    policy.decide(&ToolName::new(ANY_TOOL), permission, None)
}

fn config_for_mode(mode: SessionExecutionMode) -> FlmConfig {
    let mut cfg = FlmConfig::default();
    cfg.execution.default_mode = mode;
    cfg
}

#[test]
fn test_decision_ordering_is_approve_ask_deny() {
    assert!(Decision::Approve < Decision::AskUser);
    assert!(Decision::AskUser < Decision::Deny);
    assert_eq!(
        tighten(Decision::AskUser, Decision::Approve),
        Decision::AskUser
    );
    assert_eq!(tighten(Decision::AskUser, Decision::Deny), Decision::Deny);
    assert_eq!(tighten(Decision::Deny, Decision::Approve), Decision::Deny);
    assert_eq!(
        tighten(Decision::Approve, Decision::Approve),
        Decision::Approve
    );
}

#[test]
fn test_from_flm_config_mode_mapping_per_class() {
    // (mode, expected decision per CLASSES order: Pure, ReadLocal, WriteLocal, Network, Dangerous)
    let table: [(SessionExecutionMode, [Decision; 5]); 4] = [
        (
            SessionExecutionMode::Standard,
            [
                Decision::Approve,
                Decision::Approve,
                Decision::AskUser,
                Decision::AskUser,
                Decision::AskUser,
            ],
        ),
        (
            SessionExecutionMode::Yolo,
            [
                Decision::Approve,
                Decision::Approve,
                Decision::Approve,
                Decision::Approve,
                Decision::Approve,
            ],
        ),
        (
            SessionExecutionMode::Anonymous,
            [
                Decision::Approve,
                Decision::AskUser,
                Decision::Deny,
                Decision::AskUser,
                Decision::Deny,
            ],
        ),
        (
            SessionExecutionMode::PlanReadOnly,
            [
                Decision::Approve,
                Decision::AskUser,
                Decision::Deny,
                Decision::AskUser,
                Decision::Deny,
            ],
        ),
    ];
    for (mode, expected) in table {
        let policy = Policy::from_flm_config(&config_for_mode(mode));
        assert_eq!(policy.execution_mode, mode);
        for (permission, want) in CLASSES.into_iter().zip(expected) {
            assert_eq!(
                class_decision(&policy, permission),
                want,
                "mode {mode:?} class {permission:?}"
            );
        }
    }
}

#[test]
fn test_anonymous_floor_is_at_least_as_strict_as_default_mobile() {
    let mobile = Policy::default_mobile();
    for mode in [
        SessionExecutionMode::Anonymous,
        SessionExecutionMode::PlanReadOnly,
    ] {
        let policy = Policy::from_flm_config(&config_for_mode(mode));
        for permission in CLASSES {
            let got = class_decision(&policy, permission);
            let floor = class_decision(&mobile, permission);
            assert!(
                got >= floor,
                "mode {mode:?} class {permission:?}: {got:?} is weaker than default_mobile {floor:?}"
            );
        }
    }
}

#[test]
fn test_anonymous_config_can_only_tighten_never_loosen() -> Result<(), Box<dyn std::error::Error>> {
    let loosen = FlmConfig::from_toml(
        r#"
[execution]
default_mode = "anonymous"

[policy]
read_local = "approve"
write_local = "approve"
network = "approve"
dangerous = "approve"
"#,
    )?;
    let policy = Policy::from_flm_config(&loosen);
    assert_eq!(
        class_decision(&policy, Permission::ReadLocal),
        Decision::AskUser
    );
    assert_eq!(
        class_decision(&policy, Permission::WriteLocal),
        Decision::Deny
    );
    assert_eq!(
        class_decision(&policy, Permission::Network),
        Decision::AskUser
    );
    assert_eq!(
        class_decision(&policy, Permission::Dangerous),
        Decision::Deny
    );

    let tighten_cfg = FlmConfig::from_toml(
        r#"
[execution]
default_mode = "plan_read_only"

[policy]
pure = "ask_user"
read_local = "deny"
network = "deny"
"#,
    )?;
    let policy = Policy::from_flm_config(&tighten_cfg);
    assert_eq!(class_decision(&policy, Permission::Pure), Decision::AskUser);
    assert_eq!(
        class_decision(&policy, Permission::ReadLocal),
        Decision::Deny
    );
    assert_eq!(class_decision(&policy, Permission::Network), Decision::Deny);
    Ok(())
}

#[tokio::test]
async fn test_policy_network_deny_denies_network_tool_in_registry_from_config()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = FlmConfig::from_toml(
        r#"
[policy]
network = "deny"
"#,
    )?;
    let registry = ToolRegistry::with_builtins_and_config(Policy::from_flm_config(&cfg), &cfg);
    let network_tool = ToolName::new(NETWORK_TOOL);
    assert!(
        registry.contains(&network_tool),
        "{NETWORK_TOOL} must be a registered built-in for this test to be meaningful"
    );
    assert_eq!(
        registry.check_permission(&network_tool, None)?,
        Decision::Deny
    );
    let dispatched = registry
        .dispatch(
            &network_tool,
            &serde_json::json!({ "url": "https://example.com" }),
            None,
        )
        .await;
    match dispatched {
        Err(ToolError::PermissionDenied { permission, .. }) => {
            assert_eq!(permission, Permission::Network);
        }
        other => return Err(format!("expected PermissionDenied, got {other:?}").into()),
    }
    // A Pure tool is unaffected by the Network denial.
    assert_eq!(
        registry.check_permission(&ToolName::new(PURE_TOOL), None)?,
        Decision::Approve
    );
    Ok(())
}

#[tokio::test]
async fn test_with_builtins_and_config_applies_enabled_tools_overrides()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = FlmConfig::from_toml(
        r"
[tools.enabled_tools]
calculator = false
",
    )?;
    let registry = ToolRegistry::with_builtins_and_config(Policy::from_flm_config(&cfg), &cfg);
    assert!(!registry.is_tool_enabled(PURE_TOOL));
    assert!(
        registry
            .specs()
            .iter()
            .all(|s| s.name.as_str() != PURE_TOOL),
        "disabled tool must not be advertised in specs"
    );
    let dispatched = registry
        .dispatch(
            &ToolName::new(PURE_TOOL),
            &serde_json::json!({ "expression": "1 + 1" }),
            None,
        )
        .await;
    assert!(
        matches!(dispatched, Err(ToolError::PermissionDenied { .. })),
        "disabled tool must be refused, got {dispatched:?}"
    );

    let default_registry =
        ToolRegistry::with_builtins_and_config(Policy::default_desktop(), &FlmConfig::default());
    assert!(default_registry.is_tool_enabled(PURE_TOOL));
    Ok(())
}
