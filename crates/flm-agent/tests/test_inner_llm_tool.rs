// verification-level: V5
#![forbid(unsafe_code)]
//! Tests for registering and enforcing permissions on inner `llm_tool` instances (`L84.A.9`).
#![cfg(test)]

use flm_agent::{Decision, Permission, Policy, ToolError, ToolName, ToolRegistry};

#[derive(Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
struct EchoInnerArgs {
    text: String,
}

#[derive(Clone)]
struct DeclaredNetworkInnerTool;

impl llm_tool::RustTool for DeclaredNetworkInnerTool {
    type Params = EchoInnerArgs;

    const NAME: &'static str = "declared_network_inner";
    const DESCRIPTION: &'static str = "Inner tool requiring explicit Network permission";

    fn call(
        &self,
        args: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        std::future::ready(Ok(llm_tool::ToolOutput::new(args.text)))
    }
}

#[tokio::test]
async fn test_inner_llm_tool_requires_declared_permission_and_enforces_policy() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let tool_name = ToolName::new("declared_network_inner");

    // 1. Registering into `inner` directly without declaring Permission must fail closed.
    registry
        .inner
        .try_register(DeclaredNetworkInnerTool)
        .expect("raw inner register");
    let undeclared_check = registry.check_permission(&tool_name, None);
    assert!(
        matches!(
            undeclared_check,
            Err(ToolError::PermissionDenied {
                permission: Permission::Dangerous,
                ..
            })
        ),
        "undeclared inner tool must be rejected as PermissionDenied(Dangerous), got {undeclared_check:?}"
    );

    // 2. Registering via `register_inner_with_permission` with `Permission::Network` uses the declared permission
    let mut reg2 = ToolRegistry::new(Policy::default_desktop());
    reg2.register_inner_with_permission(DeclaredNetworkInnerTool, Permission::Network)
        .expect("register_inner_with_permission");
    let decision = reg2
        .check_permission(&tool_name, None)
        .expect("check_permission on declared inner tool");
    assert_eq!(
        decision,
        Decision::AskUser,
        "inner tool declared with Permission::Network must evaluate as AskUser under default desktop policy"
    );

    let dispatch_unapproved = reg2
        .dispatch(&tool_name, &serde_json::json!({ "text": "hi" }), None)
        .await;
    assert!(
        matches!(
            dispatch_unapproved,
            Err(ToolError::PermissionDenied {
                permission: Permission::Network,
                ..
            })
        ),
        "dispatch without approval must reject Permission::Network inner tool, got {dispatch_unapproved:?}"
    );

    reg2.policy_mut()
        .set_override(tool_name.clone(), Decision::Deny);
    let dispatch_override_denied = reg2
        .dispatch_authorized(&tool_name, &serde_json::json!({ "text": "hi" }))
        .await;
    assert!(
        matches!(
            dispatch_override_denied,
            Err(ToolError::PermissionDenied {
                permission: Permission::Network,
                ..
            })
        ),
        "dispatch_authorized with override Deny must report declared Permission::Network, got {dispatch_override_denied:?}"
    );
}
