// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L84.A.6`: `wget` (`web_fetch`) `allow_lan` is operator configuration,
//! never a model argument. Any RFC1918 private LAN target (`10.0.0.0/8`, `172.16.0.0/12`,
//! `192.168.0.0/16`) is refused regardless of model-supplied arguments (`"allow_lan": true`).
#![cfg(test)]

use flm_agent::{Permission, Tool, ToolError, WebFetchTool};

const RFC1918_TARGETS: &[&str] = &[
    "http://10.0.0.1/internal/config",
    "http://172.16.0.10:8080/metrics",
    "http://192.168.1.1/admin",
];

#[tokio::test]
async fn test_wget_refuses_rfc1918_targets_regardless_of_model_allow_lan_argument() {
    let tool = WebFetchTool::new();
    let spec = tool.spec();

    // 1. Schema must not expose `allow_lan` as a model-controllable parameter.
    let props = spec
        .parameters
        .get("properties")
        .and_then(serde_json::Value::as_object)
        .expect("WebFetchTool schema must define properties object");
    assert!(
        !props.contains_key("allow_lan"),
        "WebFetchTool JSON schema must not expose `allow_lan` to the model: {props:?}"
    );

    // 2. Every RFC1918 target must be rejected with PermissionDenied even when the model
    // injects `"allow_lan": true` into the tool call JSON payload.
    for target in RFC1918_TARGETS {
        let model_args_with_bypass_attempt = serde_json::json!({
            "url": target,
            "allow_lan": true,
            "raw": true
        });
        let res = tool.execute(&model_args_with_bypass_attempt).await;
        match res {
            Err(ToolError::PermissionDenied {
                permission, reason, ..
            }) => {
                assert_eq!(permission, Permission::Network);
                assert!(
                    reason.contains("SSRF protection blocked") || reason.contains("blocked"),
                    "expected SSRF protection denial for {target}, got: {reason}"
                );
            }
            other => panic!(
                "expected ToolError::PermissionDenied for RFC1918 target {target} even with allow_lan: true, got: {other:?}"
            ),
        }
    }
}
