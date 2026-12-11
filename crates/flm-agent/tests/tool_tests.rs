// verification-level: V5
#![forbid(unsafe_code)]
//! Unit tests for `ToolSpec` schema validation (`L72.A.2`).
#![cfg(test)]

use flm_agent::{tool::*, types::*};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct NestedWindow {
    max_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum DiscriminatedRequest {
    Status { id: String },
    Logs { id: String, window: NestedWindow },
    WaitFor { handles: Vec<String> },
}

fn make_discriminated_spec() -> ToolSpec {
    ToolSpec::from_schema::<DiscriminatedRequest>(ToolName::new("manage_tasks"), "schema")
}

#[test]
fn test_one_of_wrong_tag_and_unknown_tag_rejected() {
    let spec = make_discriminated_spec();
    assert!(matches!(
        spec.validate_args(&serde_json::json!({ "action": 42, "id": "task_0001" })),
        Err(ToolError::InvalidArgs { .. })
    ));
    assert!(matches!(
        spec.validate_args(&serde_json::json!({ "action": "nonexistent", "id": "task_0001" })),
        Err(ToolError::InvalidArgs { .. })
    ));
}

#[test]
fn test_one_of_valid_tag_bad_nested_and_array_rejected() {
    let spec = make_discriminated_spec();
    assert!(
        spec.validate_args(&serde_json::json!({ "action": "logs", "id": "task_0001", "window": { "max_bytes": 4096 } }))
            .is_ok()
    );
    let err1 = spec
        .validate_args(&serde_json::json!({ "action": "logs", "id": "task_0001", "window": { "max_bytes": "bad" } }))
        .expect_err("bad nested field");
    assert!(
        matches!(err1, ToolError::InvalidArgs { ref reason, .. } if reason.contains("max_bytes"))
    );

    assert!(
        spec.validate_args(
            &serde_json::json!({ "action": "wait_for", "handles": ["task_0001", "sub_0001"] })
        )
        .is_ok()
    );
    let err2 = spec
        .validate_args(&serde_json::json!({ "action": "wait_for", "handles": ["task_0001", 999] }))
        .expect_err("bad array element");
    assert!(
        matches!(err2, ToolError::InvalidArgs { ref reason, .. } if reason.contains("handles"))
    );
}

#[test]
fn test_ref_chain_and_depth_limit() {
    let schema = serde_json::json!({
        "$defs": {
            "HopA": { "$ref": "#/$defs/HopB" },
            "HopB": {
                "type": "object",
                "required": ["count"],
                "properties": { "count": { "type": "integer" } },
                "additionalProperties": false
            }
        },
        "$ref": "#/$defs/HopA"
    });
    let spec = ToolSpec::new(ToolName::new("ref_chain"), "test $ref chain", schema);
    assert!(
        spec.validate_args(&serde_json::json!({ "count": 7 }))
            .is_ok()
    );
    assert!(matches!(
        spec.validate_args(&serde_json::json!({ "count": "bad" })),
        Err(ToolError::InvalidArgs { ref reason, .. }) if reason.contains("count")
    ));
    let cyc = ToolSpec::new(
        ToolName::new("cyclic_ref"),
        "test depth bound",
        serde_json::json!({ "$defs": { "Node": { "$ref": "#/$defs/Node" } }, "$ref": "#/$defs/Node" }),
    );
    assert!(matches!(
        cyc.validate_args(&serde_json::json!({})),
        Err(ToolError::InvalidArgs { ref reason, .. }) if reason.contains("maximum recursion depth")
    ));
}
