// verification-level: V8
#![forbid(unsafe_code)]
//! Tests for unified agent profile assembly, capability intersection, and permission broker.
//!
//! Verifies milestones **L28.12**, **L28.14**, and **L28.15**:
//! - `AgentProfile::assemble` enforcing intersection of host, config, and model capabilities.
//! - `mobile_bundle_has_no_shell_tool` asserting shell exclusion on mobile host profile.
//! - Desktop shell inclusion when host and config permit.
//! - Anonymous mode restricting shell and file write capabilities.
//! - Models with disabled tool-calling yielding zero tool bindings.
//! - `PermissionBroker` implementations and `BrokerApprovalAdapter`.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    AgentProfile, ApprovalGrantScope, ApprovalProvider, ApprovalRequest, AutoApproveBroker,
    AutoDenyBroker, BrokerApprovalAdapter, FlmConfig, HostCapabilities, ModelCapabilities,
    ParsedToolCall, Permission, PermissionBroker, SessionExecutionMode, TokenCount, ToolCallId,
    ToolCallingStyle, ToolName,
};

#[test]
fn mobile_bundle_has_no_shell_tool() {
    let cfg = FlmConfig::default();
    let host = HostCapabilities::mobile();
    let caps = ModelCapabilities::local_default(TokenCount::new(8192));

    let assembled = AgentProfile::assemble(&cfg, host, &caps).expect("assemble mobile agent");

    // Shell tool MUST be absent on mobile profile
    assert!(
        assembled.registry.get(&ToolName::new("shell")).is_none(),
        "mobile host profile must not register shell tool"
    );
    assert!(!assembled.effective_capabilities.shell_enabled);

    // Standard mobile-safe tools MUST be present
    assert!(assembled.registry.get(&ToolName::new("clock")).is_some());
    assert!(
        assembled
            .registry
            .get(&ToolName::new("calculator"))
            .is_some()
    );
    assert!(assembled.registry.get(&ToolName::new("random")).is_some());
    assert!(
        assembled
            .registry
            .get(&ToolName::new("device_info"))
            .is_some()
    );
    assert!(assembled.registry.get(&ToolName::new("battery")).is_some());
    assert!(
        assembled
            .registry
            .get(&ToolName::new("file_read"))
            .is_some()
    );
}

#[test]
fn desktop_bundle_has_shell_tool_when_enabled() {
    let cfg = FlmConfig::default();
    let host = HostCapabilities::desktop();
    let caps = ModelCapabilities::local_default(TokenCount::new(8192));

    let assembled = AgentProfile::assemble(&cfg, host, &caps).expect("assemble desktop agent");

    #[cfg(feature = "tool-shell")]
    {
        assert!(
            assembled.registry.get(&ToolName::new("shell")).is_some(),
            "desktop profile with tool-shell feature must include shell"
        );
        assert!(assembled.effective_capabilities.shell_enabled);
    }
    assert!(assembled.effective_capabilities.tool_calling_active);
    assert!(assembled.effective_capabilities.host_fs_full_access);
}

#[test]
fn anonymous_mode_disables_shell_and_file_writes() {
    let mut cfg = FlmConfig::default();
    cfg.execution.default_mode = SessionExecutionMode::Anonymous;

    let host = HostCapabilities::desktop();
    let caps = ModelCapabilities::local_default(TokenCount::new(8192));

    let assembled = AgentProfile::assemble(&cfg, host, &caps).expect("assemble anonymous agent");

    assert!(
        assembled.registry.get(&ToolName::new("shell")).is_none(),
        "anonymous mode must strictly exclude shell tool"
    );
    assert!(
        assembled
            .registry
            .get(&ToolName::new("file_write"))
            .is_none(),
        "anonymous mode must exclude disk-mutating file_write tool"
    );
    assert!(
        assembled
            .registry
            .get(&ToolName::new("file_read"))
            .is_some(),
        "read-only file access remains available"
    );
    assert!(!assembled.effective_capabilities.shell_enabled);
    assert!(!assembled.effective_capabilities.host_fs_full_access);
}

#[test]
fn model_without_tool_calling_produces_empty_tool_registry() {
    let cfg = FlmConfig::default();
    let host = HostCapabilities::desktop();
    let mut caps = ModelCapabilities::local_default(TokenCount::new(8192));
    caps.tool_calling = ToolCallingStyle::None;

    let assembled = AgentProfile::assemble(&cfg, host, &caps).expect("assemble toolless agent");

    assert!(assembled.registry.is_empty());
    assert!(!assembled.effective_capabilities.tool_calling_active);
    assert!(!assembled.effective_capabilities.shell_enabled);
}

#[test]
fn sandboxed_host_capabilities_restrict_network_and_webview() {
    let cfg = FlmConfig::default();
    let host = HostCapabilities::sandboxed();
    let caps = ModelCapabilities::local_default(TokenCount::new(8192));

    let assembled = AgentProfile::assemble(&cfg, host, &caps).expect("assemble sandboxed agent");

    assert!(!assembled.effective_capabilities.network_enabled);
    assert!(!assembled.effective_capabilities.webview_enabled);
    assert!(!assembled.effective_capabilities.shell_enabled);
}

#[tokio::test]
async fn test_permission_brokers_and_approval_adapter() {
    let req = ApprovalRequest::new(
        "req_001",
        "shell",
        Permission::Dangerous,
        Some("cargo build".to_owned()),
        "Executing build command",
    );

    // Auto-deny broker
    let denier = AutoDenyBroker;
    let decision = denier.request(req.clone()).await;
    assert_eq!(decision, ApprovalGrantScope::DenyOnce);

    // Auto-approve broker
    let approver = AutoApproveBroker;
    let decision = approver.request(req).await;
    assert_eq!(decision, ApprovalGrantScope::AllowOnce);

    // BrokerApprovalAdapter bridging to ApprovalProvider
    let broker: Arc<dyn PermissionBroker> = Arc::new(AutoApproveBroker);
    let adapter = BrokerApprovalAdapter::new(broker);

    let parsed_call = ParsedToolCall {
        id: ToolCallId::new("call_123"),
        index: 0,
        name: "shell".to_owned(),
        arguments_raw: "{\"command\":\"ls -la\"}".to_owned(),
        arguments: serde_json::json!({
            "command": "ls -la"
        }),
        was_repaired: false,
    };

    let is_approved = adapter
        .request_approval(&parsed_call, Permission::Dangerous)
        .await;
    assert!(is_approved);
}
