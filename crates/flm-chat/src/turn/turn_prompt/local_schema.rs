// verification-level: V5
//! Prompt-size compaction of tool schemas for on-device backends.
//!
//! On a phone every prompt token costs 20-40 ms of prefill on an 8B MoE model. Tool schemas render
//! at the top of the prompt, and a few built-ins carry large nested `$defs` blocks for optional,
//! rarely used arguments: `spawn_subagent` is 5.2 KB (about 1300 tokens, roughly 30 s of prefill
//! on an iPhone 16 Pro), two thirds of it the wave/tier/capability definitions.
//!
//! [`compact_tool_specs_for_local`] keeps every required parameter and every optional parameter
//! with an inline schema (scalars, arrays of scalars, inline enums, with their descriptions), and
//! drops only optional parameters that pull in `$defs`. It then prunes definitions nothing
//! references any more. Only the rendered and grammar-constrained schema shrinks: tool execution
//! still validates against the registry's full schema, so an argument the model sends anyway
//! keeps working.

use flm_agent::ToolSpec;
/// Compacts each spec's parameter schema in place for a local backend (see the module docs).
pub(crate) fn compact_tool_specs_for_local(tools: &mut [ToolSpec]) {
    flm_agent::compact_tool_specs_for_local(tools);
}

#[cfg(test)]
mod tests {
    use flm_agent::{ToolName, ToolSpec};
    use serde_json::json;

    use super::compact_tool_specs_for_local;

    fn spec(params: serde_json::Value) -> ToolSpec {
        ToolSpec::new(ToolName::new("t"), "test tool", params)
    }

    #[test]
    fn drops_optional_ref_params_and_their_defs_but_keeps_required_and_inline() {
        let mut tools = vec![spec(json!({
            "type": "object",
            "required": ["mode"],
            "properties": {
                "mode": { "$ref": "#/$defs/Mode", "description": "required, kept" },
                "task": { "type": "string", "description": "inline, kept" },
                "wait": { "type": "boolean" },
                "tags": { "type": "array", "items": { "type": "string" } },
                "tier": { "$ref": "#/$defs/Tier" },
                "wave": { "type": "array", "items": { "$ref": "#/$defs/Spec" } }
            },
            "$defs": {
                "Mode": { "enum": ["a", "b"] },
                "Tier": { "enum": ["small", "large"] },
                "Spec": { "type": "object", "properties": { "tier": { "$ref": "#/$defs/Tier" } } }
            }
        }))];
        compact_tool_specs_for_local(&mut tools);
        let params = &tools[0].parameters;
        let props = params["properties"].as_object().expect("properties");
        let mut names: Vec<&str> = props.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(names, vec!["mode", "tags", "task", "wait"]);
        assert_eq!(props["task"]["description"], "inline, kept");
        let defs = params["$defs"]
            .as_object()
            .expect("Mode is still referenced");
        assert_eq!(defs.keys().collect::<Vec<_>>(), vec!["Mode"]);
        assert_eq!(params["required"], json!(["mode"]));
    }

    #[test]
    fn leaves_ref_free_schemas_untouched() {
        let original = json!({
            "type": "object",
            "required": ["path"],
            "properties": { "path": { "type": "string" }, "content": { "type": "string" } }
        });
        let mut tools = vec![spec(original.clone())];
        compact_tool_specs_for_local(&mut tools);
        assert_eq!(tools[0].parameters, original);
    }

    #[test]
    fn keeps_transitively_referenced_defs_of_kept_params() {
        let mut tools = vec![spec(json!({
            "type": "object",
            "required": ["outer"],
            "properties": {
                "outer": { "$ref": "#/$defs/Outer" },
                "extra": { "$ref": "#/$defs/Unused" }
            },
            "$defs": {
                "Outer": { "type": "object", "properties": { "inner": { "$ref": "#/$defs/Inner" } } },
                "Inner": { "type": "string" },
                "Unused": { "type": "integer" }
            }
        }))];
        compact_tool_specs_for_local(&mut tools);
        let mut defs: Vec<&String> = tools[0].parameters["$defs"]
            .as_object()
            .expect("defs")
            .keys()
            .collect();
        defs.sort_unstable();
        assert_eq!(defs, vec!["Inner", "Outer"]);
    }

    #[test]
    fn removes_entire_defs_and_definitions_when_all_refs_were_optional() {
        let mut tools = vec![spec(json!({
            "type": "object",
            "properties": {
                "prompt": { "type": "string" },
                "tier": { "$ref": "#/definitions/Tier" }
            },
            "definitions": {
                "Tier": { "enum": ["compact", "reasoning"] }
            }
        }))];
        compact_tool_specs_for_local(&mut tools);
        let params = &tools[0].parameters;
        assert!(params.get("definitions").is_none());
        let props = params["properties"].as_object().expect("properties");
        assert_eq!(props.keys().collect::<Vec<_>>(), vec!["prompt"]);
    }

    #[test]
    fn spawn_subagent_compaction_does_not_reject_optional_args_after_provider_sanitization() {
        use flm_agent::{SpawnSubagentTool, Tool};

        use crate::turn::schema_sanitize::{ProviderSchemaTarget, sanitize_schema_for_provider};

        let mut specs = vec![SpawnSubagentTool::with_default_policy().spec().clone()];
        compact_tool_specs_for_local(&mut specs);
        let sanitized =
            sanitize_schema_for_provider(&specs[0].parameters, ProviderSchemaTarget::OpenAi);
        assert_ne!(
            sanitized.get("additionalProperties"),
            Some(&json!(false)),
            "compacted SpawnSubagentArgs schema must never stamp additionalProperties: false"
        );
        let validated_spec = ToolSpec::new(
            specs[0].name.clone(),
            specs[0].description.clone(),
            sanitized,
        );
        validated_spec
            .validate_args(&json!({
                "task_description": "inspect workspace module",
                "model_tier": "compact",
                "tasks": [{ "prompt": "verify child step", "role": "worker" }]
            }))
            .expect("optional SpawnSubagentArgs properties must pass validation after compaction");
    }
}
