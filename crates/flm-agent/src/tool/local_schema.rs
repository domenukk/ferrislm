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

use serde_json::{Map, Value};

use super::ToolSpec;

const KEY_PROPERTIES: &str = "properties";
const KEY_REQUIRED: &str = "required";
const KEY_REF: &str = "$ref";
const KEY_ADDITIONAL_PROPERTIES: &str = "additionalProperties";
const DEF_CONTAINERS: [(&str, &str); 2] =
    [("$defs", "#/$defs/"), ("definitions", "#/definitions/")];

/// Compacts each spec's parameter schema in place for a local backend (see the module docs).
pub fn compact_tool_specs_for_local(tools: &mut [ToolSpec]) {
    for tool in tools.iter_mut() {
        if let Some(compacted) = compact_schema(&tool.parameters) {
            *tool = ToolSpec::new(tool.name.clone(), tool.description.clone(), compacted)
                .with_idempotent(tool.idempotent);
        }
    }
}

/// The compacted schema, or `None` when nothing would change.
fn compact_schema(schema: &Value) -> Option<Value> {
    let root = schema.as_object()?;
    let props = root.get(KEY_PROPERTIES)?.as_object()?;
    if !props.values().any(contains_ref) {
        return None;
    }
    let required: Vec<&str> = match root.get(KEY_REQUIRED).and_then(Value::as_array) {
        Some(arr) => arr.iter().filter_map(Value::as_str).collect(),
        None => Vec::new(),
    };
    if !props
        .iter()
        .any(|(name, prop)| !required.contains(&name.as_str()) && contains_ref(prop))
    {
        return None;
    }
    let kept: Map<String, Value> = props
        .iter()
        .filter(|(name, prop)| required.contains(&name.as_str()) || !contains_ref(prop))
        .map(|(name, prop)| (name.clone(), prop.clone()))
        .collect();
    let mut out = root.clone();
    out.insert(KEY_PROPERTIES.to_owned(), Value::Object(kept));
    // Dropping optional `$ref` properties must leave `additionalProperties: true` so neither an
    // existing `additionalProperties: false` nor subsequent provider sanitization rejects valid
    // optional arguments (such as `SpawnSubagentArgs::{tasks, model_tier}`) at validation time.
    out.insert(KEY_ADDITIONAL_PROPERTIES.to_owned(), Value::Bool(true));
    prune_unreferenced_defs(&mut out);
    Some(Value::Object(out))
}

fn contains_ref(value: &Value) -> bool {
    match value {
        Value::Object(map) => map.contains_key(KEY_REF) || map.values().any(contains_ref),
        Value::Array(items) => items.iter().any(contains_ref),
        _ => false,
    }
}

/// Removes `$defs` / `definitions` entries no longer reachable from the root's non-definition keys.
fn prune_unreferenced_defs(root: &mut Map<String, Value>) {
    for (container, prefix) in DEF_CONTAINERS {
        let (remove_all, retain_names) = {
            let Some(defs) = root.get(container).and_then(Value::as_object) else {
                continue;
            };
            let mut reachable: Vec<&str> = Vec::new();
            let mut frontier: Vec<&str> = Vec::new();
            for (key, value) in root.iter() {
                if !DEF_CONTAINERS.iter().any(|&(c, _)| c == key.as_str()) {
                    collect_refs(value, prefix, &mut frontier);
                }
            }
            while let Some(name) = frontier.pop() {
                if reachable.contains(&name) {
                    continue;
                }
                if let Some(def) = defs.get(name) {
                    collect_refs(def, prefix, &mut frontier);
                    reachable.push(name);
                }
            }
            if reachable.is_empty() {
                (true, Vec::new())
            } else if reachable.len() == defs.len() {
                continue;
            } else {
                (false, reachable.into_iter().map(str::to_owned).collect())
            }
        };
        if remove_all {
            root.remove(container);
        } else if let Some(defs_mut) = root.get_mut(container).and_then(Value::as_object_mut) {
            defs_mut.retain(|name, _| retain_names.iter().any(|r| r == name));
        }
    }
}

fn collect_refs<'a>(value: &'a Value, prefix: &str, out: &mut Vec<&'a str>) {
    match value {
        Value::Object(map) => {
            if let Some(name) = map
                .get(KEY_REF)
                .and_then(Value::as_str)
                .and_then(|r| r.strip_prefix(prefix))
            {
                out.push(name);
            }
            for child in map.values() {
                collect_refs(child, prefix, out);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_refs(item, prefix, out);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::compact_tool_specs_for_local;
    use crate::{tool::ToolSpec, types::ToolName};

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
}
