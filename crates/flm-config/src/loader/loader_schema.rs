#![forbid(unsafe_code)]
//! JSON Schema generation and provenance value display helpers for `agent.toml` (`L132.A.1`).

use std::collections::BTreeMap;

use serde::Serialize;

use super::{AGENT_TOML_SCHEMA_ID, JSON_SCHEMA_DRAFT_2020_12_URI};
use crate::schema::FlmConfig;

#[derive(Serialize)]
#[serde(untagged)]
enum SchemaNumberBound {
    Int(u32),
    Float(f64),
}

#[derive(Default, Serialize)]
struct SchemaNode {
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    schema_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    default: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    minimum: Option<SchemaNumberBound>,
    #[serde(skip_serializing_if = "Option::is_none")]
    maximum: Option<f64>,
    #[serde(rename = "enum", skip_serializing_if = "Option::is_none")]
    enum_values: Option<Vec<&'static str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    items: Option<Box<Self>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    properties: Option<BTreeMap<&'static str, Self>>,
    #[serde(
        rename = "additionalProperties",
        skip_serializing_if = "Option::is_none"
    )]
    additional_properties: Option<Box<Self>>,
    #[serde(rename = "oneOf", skip_serializing_if = "Option::is_none")]
    one_of: Option<Vec<Self>>,
}

impl SchemaNode {
    fn typed(schema_type: &'static str) -> Self {
        Self {
            schema_type: Some(schema_type),
            ..Self::default()
        }
    }

    fn string_enum(values: &[&'static str]) -> Self {
        Self {
            schema_type: Some("string"),
            enum_values: Some(values.to_vec()),
            ..Self::default()
        }
    }

    fn integer_min(min: u32) -> Self {
        Self {
            schema_type: Some("integer"),
            minimum: Some(SchemaNumberBound::Int(min)),
            ..Self::default()
        }
    }

    fn number_range(min: f64, max: f64) -> Self {
        Self {
            schema_type: Some("number"),
            minimum: Some(SchemaNumberBound::Float(min)),
            maximum: Some(max),
            ..Self::default()
        }
    }

    fn array_of(item: Self) -> Self {
        Self {
            schema_type: Some("array"),
            items: Some(Box::new(item)),
            ..Self::default()
        }
    }
}

#[derive(Serialize)]
struct AgentTomlRootSchema {
    #[serde(rename = "$schema")]
    schema_uri: &'static str,
    #[serde(rename = "$id")]
    schema_id: &'static str,
    title: &'static str,
    #[serde(rename = "type")]
    schema_type: &'static str,
    #[serde(rename = "additionalProperties")]
    additional_properties: bool,
    properties: BTreeMap<&'static str, SchemaNode>,
}

/// Generates the draft-2020-12 JSON Schema for `agent.toml` (`flm config schema`, `L132.A.1`).
#[must_use]
pub fn generate_agent_toml_json_schema() -> serde_json::Value {
    let mut props = BTreeMap::new();
    for key in [
        "backends",
        "routing",
        "scheduling",
        "filesystem",
        "shell",
        "network",
        "sandbox",
        "storage",
        "server",
        "voice",
        "mcp",
        "tools",
        "policy",
        "session",
        "agent",
        "sampling",
        "memory",
        "hub",
        "keybindings",
        "notifications",
        "engine",
        "model_tiers",
        "ext",
    ] {
        props.insert(key, SchemaNode::typed("object"));
    }
    props.insert(
        "schema_version",
        SchemaNode {
            schema_type: Some("integer"),
            default: Some(1),
            minimum: Some(SchemaNumberBound::Int(1)),
            ..SchemaNode::default()
        },
    );
    props.insert("hooks", SchemaNode::array_of(SchemaNode::typed("object")));
    props.insert(
        "instructions",
        SchemaNode::array_of(SchemaNode::typed("object")),
    );
    insert_detailed_schema_sections(&mut props);
    let root = AgentTomlRootSchema {
        schema_uri: JSON_SCHEMA_DRAFT_2020_12_URI,
        schema_id: AGENT_TOML_SCHEMA_ID,
        title: "FerrisLM Agent Configuration (agent.toml)",
        schema_type: "object",
        additional_properties: false,
        properties: props,
    };
    serde_json::to_value(&root).unwrap_or_else(|err| {
        tracing::error!(error = %err, "failed serializing AgentTomlRootSchema");
        serde_json::Value::Object(serde_json::Map::new())
    })
}

fn insert_detailed_schema_sections(props: &mut BTreeMap<&'static str, SchemaNode>) {
    props.insert(
        "cpu",
        SchemaNode {
            schema_type: Some("object"),
            description: Some(
                "Host CPU thread counts, polling, core affinity and priority ([cpu]).",
            ),
            properties: Some(BTreeMap::from([
                ("threads", SchemaNode::integer_min(1)),
                ("threads_batch", SchemaNode::integer_min(1)),
                ("poll_us", SchemaNode::integer_min(0)),
                ("affinity", SchemaNode::array_of(SchemaNode::integer_min(0))),
                ("priority", SchemaNode::string_enum(&["normal", "high"])),
            ])),
            ..SchemaNode::default()
        },
    );
    props.insert(
        "engine",
        SchemaNode {
            schema_type: Some("object"),
            description: Some(
                "Inference engine compute tunables, MoE routing, and placement ([engine]).",
            ),
            properties: Some(BTreeMap::from([
                (
                    "wgpu_shader_bounds",
                    SchemaNode::string_enum(&[
                        crate::schema::WGPU_SHADER_BOUNDS_CHECKED_STR,
                        crate::schema::WGPU_SHADER_BOUNDS_TRUSTED_STR,
                    ]),
                ),
                ("moe", SchemaNode::typed("object")),
                ("placement", SchemaNode::typed("object")),
            ])),
            ..SchemaNode::default()
        },
    );
    props.insert(
        "execution",
        SchemaNode {
            schema_type: Some("object"),
            properties: Some(BTreeMap::from([
                (
                    "default_mode",
                    SchemaNode::string_enum(&["standard", "anonymous", "yolo", "plan_read_only"]),
                ),
                ("confirm_yolo_activation", SchemaNode::typed("boolean")),
            ])),
            ..SchemaNode::default()
        },
    );
    props.insert(
        "agents",
        SchemaNode {
            schema_type: Some("object"),
            description: Some(
                "Declarative agent profiles ([agents.build], [agents.plan], [agents.explore], [agents.verify], [agents.compaction]).",
            ),
            additional_properties: Some(Box::new(SchemaNode {
                schema_type: Some("object"),
                properties: Some(BTreeMap::from([
                    ("description", SchemaNode::typed("string")),
                    (
                        "mode",
                        SchemaNode::string_enum(&["primary", "subagent", "all", "hidden"]),
                    ),
                    ("model", SchemaNode::typed("string")),
                    ("temperature", SchemaNode::number_range(0.0, 2.0)),
                    ("top_p", SchemaNode::number_range(0.0, 1.0)),
                    ("thinking_budget", SchemaNode::integer_min(0)),
                    ("max_steps", SchemaNode::integer_min(1)),
                    ("allow_file_mutations", SchemaNode::typed("boolean")),
                    (
                        "allowed_tools",
                        SchemaNode::array_of(SchemaNode::typed("string")),
                    ),
                    (
                        "denied_tools",
                        SchemaNode::array_of(SchemaNode::typed("string")),
                    ),
                    ("system_prompt", SchemaNode::typed("string")),
                ])),
                ..SchemaNode::default()
            })),
            ..SchemaNode::default()
        },
    );
    let perm_decision = SchemaNode::string_enum(&["allow", "ask", "deny"]);
    props.insert(
        "permissions",
        SchemaNode {
            schema_type: Some("object"),
            description: Some("Pattern-matched tool permission matrix ([permissions.<tool>])."),
            additional_properties: Some(Box::new(SchemaNode {
                one_of: Some(vec![
                    SchemaNode::string_enum(&["allow", "ask", "deny"]),
                    SchemaNode {
                        schema_type: Some("object"),
                        additional_properties: Some(Box::new(perm_decision)),
                        ..SchemaNode::default()
                    },
                ]),
                ..SchemaNode::default()
            })),
            ..SchemaNode::default()
        },
    );
    props.insert(
        "lsp",
        SchemaNode {
            schema_type: Some("object"),
            properties: Some(BTreeMap::from([
                ("enabled", SchemaNode::typed("boolean")),
                ("timeout_ms", SchemaNode::typed("integer")),
            ])),
            additional_properties: Some(Box::new(SchemaNode::typed("object"))),
            ..SchemaNode::default()
        },
    );
    props.insert(
        "formatters",
        SchemaNode {
            schema_type: Some("object"),
            properties: Some(BTreeMap::from([
                ("enabled", SchemaNode::typed("boolean")),
                ("format_on_edit", SchemaNode::typed("boolean")),
                ("timeout_ms", SchemaNode::typed("integer")),
            ])),
            additional_properties: Some(Box::new(SchemaNode::typed("object"))),
            ..SchemaNode::default()
        },
    );
}

impl FlmConfig {
    /// Resolves a human-readable value string for a provenance key path (`flm config show --provenance`).
    #[must_use]
    pub fn resolve_provenance_value_display(&self, key: &str) -> String {
        if let Some(scalar) = self.get_key_display(key) {
            return scalar;
        }
        if let Some(rest) = key.strip_prefix("permissions.")
            && let Some((tool, pat)) = rest.split_once('.')
        {
            let clean_pat = pat.trim_matches('"');
            if let Some(rules) = self.permissions.tools.get(tool)
                && let Some(dec) = rules.rules.get(clean_pat)
            {
                return dec.as_str().to_owned();
            }
        }
        if let Some(rest) = key.strip_prefix("agents.") {
            if let Some((name, field)) = rest.split_once('.') {
                if let Some(prof) = self.agents.get(name) {
                    match field {
                        "model" => {
                            if let Some(ref m) = prof.model {
                                return m.clone();
                            }
                        }
                        "temperature" => {
                            if let Some(t) = prof.temperature {
                                return format!("{t}");
                            }
                        }
                        "thinking_budget" => {
                            if let Some(b) = prof.thinking_budget {
                                return format!("{b}");
                            }
                        }
                        "mode" => return prof.mode.as_str().to_owned(),
                        "system_prompt" => return "<system_prompt>".to_owned(),
                        _ => {}
                    }
                }
            } else if let Some(prof) = self.agents.get(rest) {
                return format!(
                    "mode={}, allow_file_mutations={}",
                    prof.mode, prof.allow_file_mutations
                );
            }
        }
        if let Some(cmd_name) = key.strip_prefix("commands.")
            && let Some(cmd) = self.agents.commands.get(cmd_name)
        {
            return cmd
                .description
                .clone()
                .unwrap_or_else(|| cmd.template.clone());
        }
        if let Some(rest) = key.strip_prefix("cpu.") {
            match rest {
                "threads" => {
                    return match self.cpu.threads {
                        Some(t) => t.to_string(),
                        None => "<default>".to_owned(),
                    };
                }
                "threads_batch" => {
                    return match self.cpu.threads_batch {
                        Some(t) => t.to_string(),
                        None => "<default>".to_owned(),
                    };
                }
                "poll_us" => {
                    return match self.cpu.poll_us {
                        Some(p) => p.to_string(),
                        None => "<default>".to_owned(),
                    };
                }
                "affinity" => return format!("{:?}", self.cpu.affinity),
                "priority" => return self.cpu.priority.to_string(),
                _ => {}
            }
        }
        if key.starts_with("instructions.") {
            return format!("{} instruction document(s)", self.instructions.len());
        }
        "<configured>".to_owned()
    }
}
