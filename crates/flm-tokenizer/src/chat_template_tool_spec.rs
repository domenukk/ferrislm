//! Tool specification schema sanitization and XML tool-call / observation formatting.

use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

use crate::chat_template::{ChatRole, markers};

const JSON_SCHEMA_META_KEY: &str = "$schema";
const JSON_SCHEMA_TITLE_KEY: &str = "title";
const JSON_SCHEMA_TYPE_KEY: &str = "type";
const JSON_SCHEMA_OBJECT_TYPE: &str = "object";
const JSON_SCHEMA_NULL_TYPE: &str = "null";
const JSON_SCHEMA_PROPERTIES_KEY: &str = "properties";
const EMPTY_TOOL_SPEC_NAME: &str = "empty_tool";
const EMPTY_TOOL_SPEC_DESCRIPTION: &str = "Empty parameter schema";

fn canonicalize_json_value_keys(val: serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::Object(map) => {
            let mut sorted: Vec<(String, serde_json::Value)> = map.into_iter().collect();
            sorted.sort_by(|(a, _), (b, _)| a.cmp(b));
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                let prev = out.insert(k, canonicalize_json_value_keys(v));
                debug_assert!(prev.is_none());
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.into_iter().map(canonicalize_json_value_keys).collect())
        }
        other => other,
    }
}

fn serialize_canonical_json_value<S>(
    val: &serde_json::Value,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    canonicalize_json_value_keys(val.clone()).serialize(serializer)
}

/// Tool specification describing available functions exposed to the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolSpec {
    /// Unique name of the tool.
    pub name: String,
    /// Detailed description of what the tool does.
    pub description: String,
    /// JSON Schema defining the valid arguments.
    #[serde(serialize_with = "serialize_canonical_json_value")]
    pub parameters: serde_json::Value,
}

/// Sanitizes a derived tool JSON Schema value in place.
///
/// Flattens nullable `"type"` arrays (`["string", "null"]` -> `"string"`), strips `"$schema"` and
/// struct `"title"` metadata outside `"properties"`, and ensures root `"object"` schemas declare `"properties"`.
pub fn sanitize_tool_schema_value(value: &mut serde_json::Value) {
    sanitize_tool_schema_value_inner(value, false, true);
}

fn sanitize_tool_schema_value_inner(
    value: &mut serde_json::Value,
    in_properties_map: bool,
    is_root: bool,
) {
    match value {
        serde_json::Value::Object(map) => {
            if !in_properties_map {
                map.remove(JSON_SCHEMA_META_KEY);
                map.remove(JSON_SCHEMA_TITLE_KEY);
                let replacement = match map.get(JSON_SCHEMA_TYPE_KEY) {
                    Some(serde_json::Value::Array(arr)) => arr
                        .iter()
                        .find(|v| v.as_str() != Some(JSON_SCHEMA_NULL_TYPE))
                        .cloned()
                        .or_else(|| arr.first().cloned()),
                    _ => None,
                };
                if let Some(val) = replacement {
                    map.insert(JSON_SCHEMA_TYPE_KEY.to_owned(), val);
                }
                if is_root
                    && map
                        .get(JSON_SCHEMA_TYPE_KEY)
                        .and_then(serde_json::Value::as_str)
                        == Some(JSON_SCHEMA_OBJECT_TYPE)
                    && !map.contains_key(JSON_SCHEMA_PROPERTIES_KEY)
                {
                    map.insert(
                        JSON_SCHEMA_PROPERTIES_KEY.to_owned(),
                        serde_json::Value::Object(serde_json::Map::new()),
                    );
                }
            }
            for (key, val) in map {
                let child_is_props = !in_properties_map && key == JSON_SCHEMA_PROPERTIES_KEY;
                sanitize_tool_schema_value_inner(val, child_is_props, false);
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                sanitize_tool_schema_value_inner(item, false, false);
            }
        }
        serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::String(_) => {}
    }
}

#[derive(schemars::JsonSchema)]
struct EmptyToolParams {}

static EMPTY_TOOL_SCHEMA: LazyLock<serde_json::Value> = LazyLock::new(|| {
    ToolSpec::from_schema::<EmptyToolParams>(EMPTY_TOOL_SPEC_NAME, EMPTY_TOOL_SPEC_DESCRIPTION)
        .parameters
});

impl ToolSpec {
    /// Creates a new tool specification.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters: canonicalize_json_value_keys(parameters),
        }
    }

    /// Creates a new tool specification whose parameter JSON Schema is derived
    /// infallibly from the [`schemars::JsonSchema`] of `T`.
    #[must_use]
    pub fn from_schema<T: schemars::JsonSchema>(
        name: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        let mut parameters = serde_json::Value::from(schemars::schema_for!(T));
        sanitize_tool_schema_value(&mut parameters);
        Self::new(name, description, parameters)
    }

    /// Returns an empty JSON Schema object `{"properties": {}, "type": "object"}`.
    #[must_use]
    pub fn empty_parameters() -> serde_json::Value {
        EMPTY_TOOL_SCHEMA.clone()
    }
}

/// Typed tool call argument representing a named parameter key and its stringified value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallParameter {
    /// Argument parameter key.
    pub key: String,
    /// Serialized argument value.
    pub value: String,
}

impl ToolCallParameter {
    /// Creates a new tool call parameter.
    #[must_use]
    pub fn new(key: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            value: value.into(),
        }
    }
}

/// Formats a list of typed tool call parameters into Bailing V3 XML format.
///
/// Like the Bailing V3 template (and the model's own output), the line breaks once after the
/// tool name; each further `<arg_key>` follows the previous `</arg_value>` directly.
#[must_use]
pub fn format_tool_call_parameters(name: &str, params: &[ToolCallParameter]) -> String {
    let mut out = format!("<tool_call>{name}");
    if !params.is_empty() {
        out.push('\n');
    }
    for param in params {
        out.push_str("<arg_key>");
        out.push_str(&param.key);
        out.push_str("</arg_key>\n<arg_value>");
        out.push_str(&param.value);
        out.push_str("</arg_value>");
    }
    out.push_str("\n</tool_call>");
    out
}

/// Formats a tool call invocation into XML format matching Bailing V3 Jinja template.
#[must_use]
pub fn format_tool_call(name: &str, arguments: &serde_json::Value) -> String {
    if let Some(obj) = arguments.as_object() {
        let params: Vec<ToolCallParameter> = obj
            .iter()
            .map(|(k, v)| {
                let val_str = if let Some(s) = v.as_str() {
                    s.to_owned()
                } else {
                    serde_json::to_string(v).unwrap_or_else(|err| {
                        tracing::warn!("Failed to serialize tool call argument: {err}");
                        "{}".to_owned()
                    })
                };
                ToolCallParameter::new(k, val_str)
            })
            .collect();
        format_tool_call_parameters(name, &params)
    } else {
        format!("<tool_call>{name}\n</tool_call>")
    }
}

/// Formats a tool result observation into `<role>OBSERVATION</role>\n<tool_response>\n{content}\n</tool_response><|role_end|>`.
#[must_use]
pub fn format_tool_observation(content: &str) -> String {
    format!(
        "{}{}{}\n{}\n{content}\n{}{}",
        markers::ROLE_START,
        ChatRole::Tool.tag_name(),
        markers::ROLE_NAME_END,
        markers::TOOL_RESPONSE_START,
        markers::TOOL_RESPONSE_END,
        markers::ROLE_BLOCK_END
    )
}

#[cfg(test)]
mod tests {
    use super::{EmptyToolParams, ToolSpec, sanitize_tool_schema_value};

    #[derive(Debug, PartialEq, Eq, serde::Deserialize, schemars::JsonSchema)]
    struct WeatherForecastParams {
        /// Target city name.
        city: String,
        /// Forecast horizon in days.
        days: u32,
        /// Optional temperature unit override.
        unit: Option<String>,
    }

    #[derive(schemars::JsonSchema)]
    struct TitledDocParams {
        title: String,
        subtitle: Option<String>,
    }

    #[test]
    fn test_sanitize_tool_schema_value_preserves_property_named_title() {
        let sample = TitledDocParams {
            title: "Guide".to_owned(),
            subtitle: Some("Intro".to_owned()),
        };
        assert_eq!(sample.title, "Guide");
        assert_eq!(sample.subtitle.as_deref(), Some("Intro"));

        let mut raw = serde_json::Value::from(schemars::schema_for!(TitledDocParams));
        sanitize_tool_schema_value(&mut raw);
        assert!(raw.get("$schema").is_none());
        assert!(raw.get("title").is_none());
        assert_eq!(
            raw.get("properties")
                .and_then(|p| p.get("title"))
                .and_then(|t| t.get("type"))
                .and_then(serde_json::Value::as_str),
            Some("string")
        );
        assert_eq!(
            raw.get("properties")
                .and_then(|p| p.get("subtitle"))
                .and_then(|t| t.get("type"))
                .and_then(serde_json::Value::as_str),
            Some("string")
        );
    }

    #[test]
    fn test_tool_spec_empty_parameters_canonical_json() {
        let params = ToolSpec::empty_parameters();
        let serialized =
            serde_json::to_string(&params).expect("empty_parameters must serialize to JSON");
        assert_eq!(serialized, r#"{"properties":{},"type":"object"}"#);

        let spec = ToolSpec::from_schema::<EmptyToolParams>("ping", "Check service liveness");
        assert_eq!(spec.name, "ping");
        assert_eq!(spec.description, "Check service liveness");
        assert_eq!(spec.parameters, params);
        assert!(spec.parameters.get("$schema").is_none());
        assert!(spec.parameters.get("title").is_none());
    }

    #[test]
    fn test_tool_spec_from_schema_multi_field_struct() {
        let spec = ToolSpec::from_schema::<WeatherForecastParams>(
            "weather_forecast",
            "Fetch multi-day weather forecast",
        );
        assert_eq!(spec.name, "weather_forecast");
        assert_eq!(spec.description, "Fetch multi-day weather forecast");
        assert!(spec.parameters.get("$schema").is_none());
        assert!(spec.parameters.get("title").is_none());
        assert_eq!(spec.parameters["type"], "object");

        let required = spec.parameters["required"]
            .as_array()
            .expect("required must be an array");
        assert_eq!(
            required,
            &vec![
                serde_json::Value::String("city".to_owned()),
                serde_json::Value::String("days".to_owned()),
            ]
        );

        let props = spec.parameters["properties"]
            .as_object()
            .expect("properties must be an object");
        let prop_keys: Vec<&str> = props.keys().map(String::as_str).collect();
        assert_eq!(prop_keys, vec!["city", "days", "unit"]);
        assert_eq!(props["city"]["type"], "string");
        assert_eq!(props["city"]["description"], "Target city name.");
        assert_eq!(props["days"]["type"], "integer");
        assert_eq!(props["unit"]["type"], "string");

        let parsed: WeatherForecastParams =
            serde_json::from_str(r#"{"city":"Zurich","days":5,"unit":"celsius"}"#)
                .expect("deserialize sample WeatherForecastParams");
        assert_eq!(parsed.city, "Zurich");
        assert_eq!(parsed.days, 5);
        assert_eq!(parsed.unit.as_deref(), Some("celsius"));
    }
}
