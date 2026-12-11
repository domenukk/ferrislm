#![forbid(unsafe_code)]
//! Canonical cross-platform (`native` + `wasm32`) JSON Schema provider sanitizer (`L81.H`, `L83.D.5`, `L104.D.2`, `L181.A`).

use serde_json::{Map, Value};

const MAX_SCHEMA_SANITIZE_DEPTH: usize = 8;

const SCHEMA_KEY_TYPE: &str = "type";
const SCHEMA_KEY_PROPERTIES: &str = "properties";
const SCHEMA_KEY_DESCRIPTION: &str = "description";
const SCHEMA_KEY_ENUM: &str = "enum";
const SCHEMA_KEY_REQUIRED: &str = "required";
const SCHEMA_KEY_ITEMS: &str = "items";
const SCHEMA_KEY_NULLABLE: &str = "nullable";
const SCHEMA_KEY_ANY_OF: &str = "anyOf";
const SCHEMA_KEY_ONE_OF: &str = "oneOf";
const SCHEMA_KEY_ALL_OF: &str = "allOf";
const SCHEMA_KEY_DEFINITIONS: &str = "definitions";
const SCHEMA_KEY_DEFS: &str = "$defs";
const SCHEMA_KEY_REF: &str = "$ref";
const SCHEMA_KEY_SCHEMA: &str = "$schema";
const SCHEMA_KEY_PATTERN_PROPERTIES: &str = "patternProperties";
const SCHEMA_KEY_DEFAULT: &str = "default";
const SCHEMA_KEY_MIN_ITEMS: &str = "minItems";
const SCHEMA_KEY_ADDITIONAL_PROPERTIES: &str = "additionalProperties";

const SCHEMA_REF_PREFIX_DEFINITIONS: &str = "#/definitions/";
const SCHEMA_REF_PREFIX_DEFS: &str = "#/$defs/";

const SCHEMA_TYPE_OBJECT: &str = "object";
const SCHEMA_TYPE_ARRAY: &str = "array";
const SCHEMA_TYPE_STRING: &str = "string";
const SCHEMA_TYPE_NULL: &str = "null";

const ENDPOINT_SUBSTR_GEMINI: &str = "generativelanguage.googleapis.com";
const ENDPOINT_SUBSTR_ANTHROPIC: &str = "anthropic";
const MODEL_SUBSTR_GEMINI: &str = "gemini";
const MODEL_SUBSTR_CLAUDE: &str = "claude";

/// Trait implemented by provider protocol descriptors that distinguish native Gemini REST from OpenAI-compatible wire protocols.
pub trait IsGeminiNativeProtocol {
    /// Returns `true` when the wire protocol is Google Gemini native (`v1beta`).
    fn is_gemini_native(&self) -> bool;
}

impl IsGeminiNativeProtocol for bool {
    fn is_gemini_native(&self) -> bool {
        *self
    }
}

/// Target API provider schema dialect for tool parameter sanitization (`L81.H`, `L83.D.5`, `L181.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderSchemaTarget {
    /// Google Gemini `v1beta` `functionDeclarations` `OpenAPI` 3.0 subset.
    Gemini,
    /// Anthropic Claude `input_schema` subset.
    Anthropic,
    /// `OpenAI` / local GBNF grammar subset.
    OpenAi,
    /// Alias for [`Self::OpenAi`] standard tool schema dialect.
    OpenAiStandard,
    /// Alias for [`Self::OpenAi`] compatible tool schema dialect.
    OpenAiCompatible,
}

impl ProviderSchemaTarget {
    /// Infers the target schema dialect from the resolved protocol, endpoint URL, and model identifier (`L81.H`).
    #[must_use]
    pub fn from_endpoint_and_model<P: IsGeminiNativeProtocol + Copy>(
        protocol: P,
        endpoint_url: &str,
        model_id: &str,
    ) -> Self {
        let ep_lower = endpoint_url.to_ascii_lowercase();
        let model_lower = model_id.to_ascii_lowercase();
        if protocol.is_gemini_native()
            || ep_lower.contains(ENDPOINT_SUBSTR_GEMINI)
            || model_lower.contains(MODEL_SUBSTR_GEMINI)
        {
            Self::Gemini
        } else if ep_lower.contains(ENDPOINT_SUBSTR_ANTHROPIC)
            || model_lower.contains(MODEL_SUBSTR_CLAUDE)
            || model_lower.contains(ENDPOINT_SUBSTR_ANTHROPIC)
        {
            Self::Anthropic
        } else {
            Self::OpenAi
        }
    }
}

/// Normalizes a raw MCP `inputSchema` (such as empty `{}` or Pydantic `$defs` + `anyOf` schemas)
/// into a canonical self-contained root `{"type": "object", "properties": {...}}` schema (`L104.D.2`).
#[must_use]
pub fn normalize_mcp_input_schema(schema: &Value) -> Value {
    sanitize_schema_for_provider(schema, ProviderSchemaTarget::Anthropic)
}

/// Recursively sanitizes a JSON Schema for the target provider (`Gemini`, `Anthropic`, or `OpenAi`) (`L81.H`, `L83.D.5`, `L181.A`).
#[must_use]
pub fn sanitize_schema_for_provider(schema: &Value, target: ProviderSchemaTarget) -> Value {
    let defs = schema
        .as_object()
        .and_then(|m| {
            m.get(SCHEMA_KEY_DEFINITIONS)
                .or_else(|| m.get(SCHEMA_KEY_DEFS))
        })
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_else(Map::new);
    sanitize_schema_inner(schema, &defs, target, 0)
}

fn empty_object_schema_value() -> Value {
    crate::tool::ToolSpec::empty_parameters()
}

fn is_keyword_allowed(key: &str, target: ProviderSchemaTarget) -> bool {
    match target {
        ProviderSchemaTarget::Gemini => matches!(
            key,
            SCHEMA_KEY_TYPE
                | SCHEMA_KEY_DESCRIPTION
                | SCHEMA_KEY_ENUM
                | SCHEMA_KEY_PROPERTIES
                | SCHEMA_KEY_REQUIRED
                | SCHEMA_KEY_ITEMS
                | SCHEMA_KEY_NULLABLE
                | SCHEMA_KEY_ANY_OF
                | SCHEMA_KEY_ONE_OF
                | SCHEMA_KEY_ALL_OF
        ),
        ProviderSchemaTarget::Anthropic => !matches!(
            key,
            SCHEMA_KEY_PATTERN_PROPERTIES
                | SCHEMA_KEY_DEFAULT
                | SCHEMA_KEY_MIN_ITEMS
                | SCHEMA_KEY_SCHEMA
                | SCHEMA_KEY_DEFINITIONS
                | SCHEMA_KEY_DEFS
        ),
        ProviderSchemaTarget::OpenAi
        | ProviderSchemaTarget::OpenAiStandard
        | ProviderSchemaTarget::OpenAiCompatible => !matches!(
            key,
            SCHEMA_KEY_SCHEMA | SCHEMA_KEY_DEFINITIONS | SCHEMA_KEY_DEFS
        ),
    }
}

fn sanitize_schema_inner(
    schema: &Value,
    defs: &Map<String, Value>,
    target: ProviderSchemaTarget,
    depth: usize,
) -> Value {
    if depth > MAX_SCHEMA_SANITIZE_DEPTH {
        return empty_object_schema_value();
    }
    match schema {
        Value::Object(map) => sanitize_schema_object(map, defs, target, depth),
        Value::Bool(_) => empty_object_schema_value(),
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|item| sanitize_schema_inner(item, defs, target, depth + 1))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn sanitize_schema_object(
    map: &Map<String, Value>,
    defs: &Map<String, Value>,
    target: ProviderSchemaTarget,
    depth: usize,
) -> Value {
    if let Some(ref_str) = map.get(SCHEMA_KEY_REF).and_then(Value::as_str) {
        let def_name = ref_str
            .strip_prefix(SCHEMA_REF_PREFIX_DEFINITIONS)
            .or_else(|| ref_str.strip_prefix(SCHEMA_REF_PREFIX_DEFS))
            .unwrap_or(ref_str);
        if let Some(target_def) = defs.get(def_name) {
            let mut resolved = sanitize_schema_inner(target_def, defs, target, depth + 1);
            if resolved != empty_object_schema_value()
                && let (Some(desc), Value::Object(res_map)) = (
                    map.get(SCHEMA_KEY_DESCRIPTION).and_then(Value::as_str),
                    &mut resolved,
                )
            {
                res_map.insert(
                    SCHEMA_KEY_DESCRIPTION.to_owned(),
                    Value::String(desc.to_owned()),
                );
            }
            return resolved;
        }
        return empty_object_schema_value();
    }

    let mut out = Map::new();
    for (k, v) in map {
        if !is_keyword_allowed(k.as_str(), target) {
            continue;
        }
        if target == ProviderSchemaTarget::Gemini
            && k == SCHEMA_KEY_TYPE
            && let Value::Array(types) = v
        {
            let non_null: Vec<&str> = types
                .iter()
                .filter_map(Value::as_str)
                .filter(|t| *t != SCHEMA_TYPE_NULL)
                .collect();
            let has_null = types.iter().any(|t| t.as_str() == Some(SCHEMA_TYPE_NULL));
            let primary = match non_null.first() {
                Some(&s) => s.to_owned(),
                None => SCHEMA_TYPE_STRING.to_owned(),
            };
            out.insert(SCHEMA_KEY_TYPE.to_owned(), Value::String(primary));
            if has_null {
                out.insert(SCHEMA_KEY_NULLABLE.to_owned(), Value::Bool(true));
            }
            continue;
        }
        if matches!(
            k.as_str(),
            SCHEMA_KEY_ANY_OF | SCHEMA_KEY_ONE_OF | SCHEMA_KEY_ALL_OF
        ) && let Value::Array(variants) = v
        {
            let non_null: Vec<&Value> = variants
                .iter()
                .filter(|item| {
                    item.get(SCHEMA_KEY_TYPE).and_then(Value::as_str) != Some(SCHEMA_TYPE_NULL)
                })
                .collect();
            if let Some(first_non_null) = non_null.first()
                && (target == ProviderSchemaTarget::Gemini
                    || (non_null.len() == 1 && variants.len() > 1))
            {
                if let Value::Object(sub_map) =
                    sanitize_schema_inner(first_non_null, defs, target, depth + 1)
                {
                    for (sk, sv) in sub_map {
                        if sk != SCHEMA_KEY_DESCRIPTION || !out.contains_key(SCHEMA_KEY_DESCRIPTION)
                        {
                            out.insert(sk, sv);
                        }
                    }
                }
                if target == ProviderSchemaTarget::Gemini && variants.len() > non_null.len() {
                    out.insert(SCHEMA_KEY_NULLABLE.to_owned(), Value::Bool(true));
                }
                continue;
            }
        }
        if k == SCHEMA_KEY_PROPERTIES
            && let Value::Object(props) = v
        {
            let mut clean_props = Map::new();
            for (pk, pv) in props {
                clean_props.insert(
                    pk.clone(),
                    sanitize_schema_inner(pv, defs, target, depth + 1),
                );
            }
            out.insert(SCHEMA_KEY_PROPERTIES.to_owned(), Value::Object(clean_props));
            continue;
        }
        out.insert(k.clone(), sanitize_schema_inner(v, defs, target, depth + 1));
    }
    finalize_sanitized_schema_object(&mut out, target, depth);
    Value::Object(out)
}

fn finalize_sanitized_schema_object(
    out: &mut Map<String, Value>,
    target: ProviderSchemaTarget,
    depth: usize,
) {
    if depth == 0 {
        out.insert(
            SCHEMA_KEY_TYPE.to_owned(),
            Value::String(SCHEMA_TYPE_OBJECT.to_owned()),
        );
        if !out.contains_key(SCHEMA_KEY_PROPERTIES) {
            out.insert(SCHEMA_KEY_PROPERTIES.to_owned(), Value::Object(Map::new()));
        }
        if matches!(
            target,
            ProviderSchemaTarget::OpenAi
                | ProviderSchemaTarget::OpenAiStandard
                | ProviderSchemaTarget::OpenAiCompatible
        ) && !out.contains_key(SCHEMA_KEY_ADDITIONAL_PROPERTIES)
        {
            out.insert(
                SCHEMA_KEY_ADDITIONAL_PROPERTIES.to_owned(),
                Value::Bool(false),
            );
        }
    } else if !out.contains_key(SCHEMA_KEY_TYPE) {
        if out.contains_key(SCHEMA_KEY_PROPERTIES) {
            out.insert(
                SCHEMA_KEY_TYPE.to_owned(),
                Value::String(SCHEMA_TYPE_OBJECT.to_owned()),
            );
        } else if out.contains_key(SCHEMA_KEY_ITEMS) {
            out.insert(
                SCHEMA_KEY_TYPE.to_owned(),
                Value::String(SCHEMA_TYPE_ARRAY.to_owned()),
            );
        } else if target == ProviderSchemaTarget::Gemini {
            out.insert(
                SCHEMA_KEY_TYPE.to_owned(),
                Value::String(SCHEMA_TYPE_STRING.to_owned()),
            );
        } else {
            out.insert(
                SCHEMA_KEY_TYPE.to_owned(),
                Value::String(SCHEMA_TYPE_OBJECT.to_owned()),
            );
        }
    }
    if out.get(SCHEMA_KEY_TYPE).and_then(Value::as_str) == Some(SCHEMA_TYPE_OBJECT)
        && !out.contains_key(SCHEMA_KEY_PROPERTIES)
    {
        out.insert(SCHEMA_KEY_PROPERTIES.to_owned(), Value::Object(Map::new()));
    }
    if target == ProviderSchemaTarget::Gemini
        && let Some(Value::Array(req_arr)) = out.get(SCHEMA_KEY_REQUIRED).cloned()
    {
        if let Some(Value::Object(props)) = out.get(SCHEMA_KEY_PROPERTIES) {
            let filtered: Vec<Value> = req_arr
                .into_iter()
                .filter(|r| r.as_str().is_some_and(|s| props.contains_key(s)))
                .collect();
            if filtered.is_empty() {
                out.remove(SCHEMA_KEY_REQUIRED);
            } else {
                out.insert(SCHEMA_KEY_REQUIRED.to_owned(), Value::Array(filtered));
            }
        } else {
            out.remove(SCHEMA_KEY_REQUIRED);
        }
    }
}
