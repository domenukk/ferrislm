#![forbid(unsafe_code)]
//! Normative JSON Schema keyword table validation and compilation (`Track L143.C.2`).
//!
//! Enforces ecosystem §3.3 item 3:
//! Supported keywords:
//! `type`, `properties`, `required`, `additionalProperties` (boolean or schema), `items`,
//! `prefixItems`, `minItems`, `maxItems`, `enum`, `const`, `anyOf`, `oneOf`, `allOf` (merged),
//! local `$ref`/`$defs`, `minLength`, `maxLength`, integer `minimum`/`maximum`, `pattern`
//! (supported subset), and `format` (`date`, `time`, `date-time`, `uuid`).
//!
//! Any keyword outside this supported table fails validation with an error naming the unsupported keyword.

use flm_common::{Error, Result};
use serde_json::Value;

use crate::constrained::{
    ArraySchema, CompiledSchema, IntegerSchema, NumberSchema, ObjectSchema, SchemaNode,
    StringSchema,
};

/// Type keyword.
pub const KEY_TYPE: &str = "type";
/// Properties keyword.
pub const KEY_PROPERTIES: &str = "properties";
/// Required keyword.
pub const KEY_REQUIRED: &str = "required";
/// Additional properties keyword.
pub const KEY_ADDITIONAL_PROPERTIES: &str = "additionalProperties";
/// Items keyword.
pub const KEY_ITEMS: &str = "items";
/// Prefix items keyword (tuple validation).
pub const KEY_PREFIX_ITEMS: &str = "prefixItems";
/// Minimum items keyword.
pub const KEY_MIN_ITEMS: &str = "minItems";
/// Maximum items keyword.
pub const KEY_MAX_ITEMS: &str = "maxItems";
/// Enum keyword.
pub const KEY_ENUM: &str = "enum";
/// Const keyword.
pub const KEY_CONST: &str = "const";
/// `AnyOf` keyword.
pub const KEY_ANY_OF: &str = "anyOf";
/// `OneOf` keyword.
pub const KEY_ONE_OF: &str = "oneOf";
/// `AllOf` keyword.
pub const KEY_ALL_OF: &str = "allOf";
/// Ref keyword.
pub const KEY_REF: &str = "$ref";
/// Defs keyword.
pub const KEY_DEFS: &str = "$defs";
/// Minimum length keyword.
pub const KEY_MIN_LENGTH: &str = "minLength";
/// Maximum length keyword.
pub const KEY_MAX_LENGTH: &str = "maxLength";
/// Minimum value keyword.
pub const KEY_MINIMUM: &str = "minimum";
/// Maximum value keyword.
pub const KEY_MAXIMUM: &str = "maximum";
/// Pattern keyword.
pub const KEY_PATTERN: &str = "pattern";
/// Format keyword.
pub const KEY_FORMAT: &str = "format";

/// Exact list of supported JSON Schema keywords per ecosystem §3.3 item 3.
pub const SUPPORTED_KEYWORDS: &[&str] = &[
    KEY_TYPE,
    KEY_PROPERTIES,
    KEY_REQUIRED,
    KEY_ADDITIONAL_PROPERTIES,
    KEY_ITEMS,
    KEY_PREFIX_ITEMS,
    KEY_MIN_ITEMS,
    KEY_MAX_ITEMS,
    KEY_ENUM,
    KEY_CONST,
    KEY_ANY_OF,
    KEY_ONE_OF,
    KEY_ALL_OF,
    KEY_REF,
    KEY_DEFS,
    KEY_MIN_LENGTH,
    KEY_MAX_LENGTH,
    KEY_MINIMUM,
    KEY_MAXIMUM,
    KEY_PATTERN,
    KEY_FORMAT,
];

/// Date format keyword.
pub const FORMAT_DATE: &str = "date";
/// Time format keyword.
pub const FORMAT_TIME: &str = "time";
/// Date-time format keyword.
pub const FORMAT_DATE_TIME: &str = "date-time";
/// UUID format keyword.
pub const FORMAT_UUID: &str = "uuid";

/// Supported string formats per ecosystem §3.3 item 3.
pub const SUPPORTED_FORMATS: &[&str] = &[FORMAT_DATE, FORMAT_TIME, FORMAT_DATE_TIME, FORMAT_UUID];

/// Supported JSON Schema core primitive types.
pub const SUPPORTED_TYPES: &[&str] = &[
    "object",
    "array",
    "string",
    "integer",
    "number",
    "boolean",
    "null",
    "json_object",
];

const MAX_REF_RESOLUTION_DEPTH: usize = 32;

/// Check whether a keyword is in the normative supported table.
#[must_use]
pub fn is_supported_keyword(kw: &str) -> bool {
    SUPPORTED_KEYWORDS.contains(&kw)
}

/// Check whether a string format is in the normative supported table.
#[must_use]
pub fn is_supported_format(fmt: &str) -> bool {
    SUPPORTED_FORMATS.contains(&fmt)
}

/// Check whether a type name is in the supported types table.
#[must_use]
pub fn is_supported_type(typ: &str) -> bool {
    SUPPORTED_TYPES.contains(&typ)
}

/// Validate a JSON Schema value strictly against the normative keyword table.
///
/// Any keyword not present in [`SUPPORTED_KEYWORDS`] fails validation with an error naming the keyword.
///
/// # Errors
/// Returns [`Error::Config`] if an unsupported keyword, type, or format is encountered,
/// or if syntax constraints (such as invalid regex patterns) are violated.
pub fn validate_json_schema(val: &Value) -> Result<()> {
    validate_schema_node(val)
}

fn validate_schema_node(val: &Value) -> Result<()> {
    match val {
        Value::Bool(_) => Ok(()),
        Value::Object(map) => {
            for key in map.keys() {
                if !is_supported_keyword(key.as_str()) {
                    return Err(Error::Config(format!(
                        "Unsupported JSON Schema keyword '{key}'"
                    )));
                }
            }

            if let Some(type_val) = map.get(KEY_TYPE) {
                validate_type_field(type_val)?;
            }

            if let Some(props_val) = map.get(KEY_PROPERTIES) {
                let Some(props_map) = props_val.as_object() else {
                    return Err(Error::Config(
                        "JSON Schema 'properties' must be an object".into(),
                    ));
                };
                for (_, sub_val) in props_map {
                    validate_schema_node(sub_val)?;
                }
            }

            if let Some(req_val) = map.get(KEY_REQUIRED) {
                let Some(req_arr) = req_val.as_array() else {
                    return Err(Error::Config(
                        "JSON Schema 'required' must be an array of strings".into(),
                    ));
                };
                for item in req_arr {
                    if item.as_str().is_none() {
                        return Err(Error::Config(
                            "JSON Schema 'required' array elements must be strings".into(),
                        ));
                    }
                }
            }

            if let Some(add_props) = map.get(KEY_ADDITIONAL_PROPERTIES) {
                match add_props {
                    Value::Bool(_) => {}
                    Value::Object(_) => validate_schema_node(add_props)?,
                    _ => {
                        return Err(Error::Config(
                            "JSON Schema 'additionalProperties' must be a boolean or object".into(),
                        ));
                    }
                }
            }

            if let Some(items_val) = map.get(KEY_ITEMS) {
                match items_val {
                    Value::Bool(_) | Value::Object(_) => validate_schema_node(items_val)?,
                    Value::Array(items_arr) => {
                        for item in items_arr {
                            validate_schema_node(item)?;
                        }
                    }
                    _ => {
                        return Err(Error::Config(
                            "JSON Schema 'items' must be a schema or array of schemas".into(),
                        ));
                    }
                }
            }

            if let Some(prefix_val) = map.get(KEY_PREFIX_ITEMS) {
                let Some(prefix_arr) = prefix_val.as_array() else {
                    return Err(Error::Config(
                        "JSON Schema 'prefixItems' must be an array of schemas".into(),
                    ));
                };
                for item in prefix_arr {
                    validate_schema_node(item)?;
                }
            }

            if let Some(any_of) = map.get(KEY_ANY_OF) {
                validate_schema_array(any_of, KEY_ANY_OF)?;
            }
            if let Some(one_of) = map.get(KEY_ONE_OF) {
                validate_schema_array(one_of, KEY_ONE_OF)?;
            }
            if let Some(all_of) = map.get(KEY_ALL_OF) {
                validate_schema_array(all_of, KEY_ALL_OF)?;
            }

            if let Some(defs_val) = map.get(KEY_DEFS) {
                let Some(defs_map) = defs_val.as_object() else {
                    return Err(Error::Config(
                        "JSON Schema '$defs' must be an object".into(),
                    ));
                };
                for (_, def_schema) in defs_map {
                    validate_schema_node(def_schema)?;
                }
            }

            if let Some(ref_val) = map.get(KEY_REF) {
                let Some(r) = ref_val.as_str() else {
                    return Err(Error::Config("JSON Schema '$ref' must be a string".into()));
                };
                if !r.starts_with('#') {
                    return Err(Error::Config(format!(
                        "Unsupported non-local $ref '{r}': only local references starting with '#' are supported"
                    )));
                }
            }

            if let Some(pat_val) = map.get(KEY_PATTERN) {
                let Some(pat_str) = pat_val.as_str() else {
                    return Err(Error::Config(
                        "JSON Schema 'pattern' must be a string".into(),
                    ));
                };
                validate_regex_pattern(pat_str)?;
            }

            if let Some(fmt_val) = map.get(KEY_FORMAT) {
                let Some(fmt_str) = fmt_val.as_str() else {
                    return Err(Error::Config(
                        "JSON Schema 'format' must be a string".into(),
                    ));
                };
                if !is_supported_format(fmt_str) {
                    return Err(Error::Config(format!(
                        "Unsupported format '{fmt_str}'; supported formats are: date, time, date-time, uuid"
                    )));
                }
            }

            validate_bounds(map)?;
            Ok(())
        }
        _ => Err(Error::Config(
            "JSON Schema root must be an object or boolean".into(),
        )),
    }
}

fn validate_type_field(type_val: &Value) -> Result<()> {
    match type_val {
        Value::String(s) => {
            if !is_supported_type(s.as_str()) {
                return Err(Error::Config(format!(
                    "Unsupported JSON Schema type: '{s}'"
                )));
            }
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err(Error::Config(
                    "JSON Schema 'type' array must not be empty".into(),
                ));
            }
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(Error::Config(
                        "JSON Schema 'type' array elements must be strings".into(),
                    ));
                };
                if !is_supported_type(s) {
                    return Err(Error::Config(format!(
                        "Unsupported JSON Schema type: '{s}'"
                    )));
                }
            }
        }
        _ => {
            return Err(Error::Config(
                "JSON Schema 'type' must be a string or array of strings".into(),
            ));
        }
    }
    Ok(())
}

fn validate_schema_array(val: &Value, kw: &str) -> Result<()> {
    let Some(arr) = val.as_array() else {
        return Err(Error::Config(format!(
            "JSON Schema '{kw}' must be an array"
        )));
    };
    for item in arr {
        validate_schema_node(item)?;
    }
    Ok(())
}

fn validate_bounds(map: &serde_json::Map<String, Value>) -> Result<()> {
    if let Some(min_items) = map.get(KEY_MIN_ITEMS)
        && min_items.as_u64().is_none()
    {
        return Err(Error::Config(
            "JSON Schema 'minItems' must be a non-negative integer".into(),
        ));
    }
    if let Some(max_items) = map.get(KEY_MAX_ITEMS)
        && max_items.as_u64().is_none()
    {
        return Err(Error::Config(
            "JSON Schema 'maxItems' must be a non-negative integer".into(),
        ));
    }
    if let Some(min_len) = map.get(KEY_MIN_LENGTH)
        && min_len.as_u64().is_none()
    {
        return Err(Error::Config(
            "JSON Schema 'minLength' must be a non-negative integer".into(),
        ));
    }
    if let Some(max_len) = map.get(KEY_MAX_LENGTH)
        && max_len.as_u64().is_none()
    {
        return Err(Error::Config(
            "JSON Schema 'maxLength' must be a non-negative integer".into(),
        ));
    }
    if let Some(min_v) = map.get(KEY_MINIMUM)
        && min_v.as_i64().is_none()
        && min_v.as_f64().is_none()
    {
        return Err(Error::Config(
            "JSON Schema 'minimum' must be a number".into(),
        ));
    }
    if let Some(max_v) = map.get(KEY_MAXIMUM)
        && max_v.as_i64().is_none()
        && max_v.as_f64().is_none()
    {
        return Err(Error::Config(
            "JSON Schema 'maximum' must be a number".into(),
        ));
    }
    Ok(())
}

fn validate_regex_pattern(pat: &str) -> Result<()> {
    let mut paren_depth: i32 = 0;
    let mut in_bracket = false;
    let mut chars = pat.chars().peekable();
    let mut prev_char: Option<char> = None;

    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                let Some(escaped) = chars.next() else {
                    return Err(Error::Config(format!(
                        "Invalid regex pattern '{pat}': trailing backslash escape"
                    )));
                };
                prev_char = Some(escaped);
                continue;
            }
            '[' if !in_bracket => {
                in_bracket = true;
            }
            ']' if in_bracket => {
                in_bracket = false;
            }
            '(' if !in_bracket => {
                paren_depth += 1;
            }
            ')' if !in_bracket => {
                paren_depth -= 1;
                if paren_depth < 0 {
                    return Err(Error::Config(format!(
                        "Invalid regex pattern '{pat}': unmatched closing parenthesis"
                    )));
                }
            }
            '*' | '+' | '?'
                if !in_bracket
                    && (prev_char.is_none()
                        || prev_char == Some('(')
                        || prev_char == Some('|')) =>
            {
                return Err(Error::Config(format!(
                    "Invalid regex pattern '{pat}': quantifier without operand"
                )));
            }
            '{' if !in_bracket => {
                let mut brace_content = String::new();
                let mut closed = false;
                while let Some(&c) = chars.peek() {
                    let next_ch = chars.next();
                    if c == '}' {
                        closed = true;
                        break;
                    }
                    if let Some(ch_val) = next_ch {
                        brace_content.push(ch_val);
                    }
                }
                if !closed {
                    return Err(Error::Config(format!(
                        "Invalid regex pattern '{pat}': unclosed range quantifier"
                    )));
                }
                let valid_range = brace_content.split(',').all(|part| {
                    let trimmed = part.trim();
                    trimmed.is_empty() || trimmed.chars().all(|d| d.is_ascii_digit())
                });
                if !valid_range || brace_content.is_empty() {
                    return Err(Error::Config(format!(
                        "Invalid regex pattern '{pat}': invalid repetition range '{{{brace_content}}}'"
                    )));
                }
            }
            _ => {}
        }
        prev_char = Some(ch);
    }

    if paren_depth != 0 {
        return Err(Error::Config(format!(
            "Invalid regex pattern '{pat}': unbalanced parentheses"
        )));
    }
    if in_bracket {
        return Err(Error::Config(format!(
            "Invalid regex pattern '{pat}': unclosed character class"
        )));
    }
    Ok(())
}

/// Resolve a local JSON pointer (`#/$defs/name` or `#/properties/x`) against a root value.
fn resolve_local_pointer<'a>(root: &'a Value, pointer: &str) -> Result<&'a Value> {
    if pointer == "#" || pointer.is_empty() {
        return Ok(root);
    }
    if !pointer.starts_with("#/") {
        return Err(Error::Config(format!(
            "Unsupported non-local $ref '{pointer}': only local references starting with '#' are supported"
        )));
    }
    let path = &pointer[2..];
    let mut current = root;
    for segment in path.split('/') {
        let decoded = segment.replace("~1", "/").replace("~0", "~");
        if let Some(map) = current.as_object() {
            if let Some(next) = map.get(&decoded) {
                current = next;
            } else {
                return Err(Error::Config(format!(
                    "Unresolvable $ref '{pointer}': property '{decoded}' not found"
                )));
            }
        } else if let Some(arr) = current.as_array() {
            let Ok(idx) = decoded.parse::<usize>() else {
                return Err(Error::Config(format!(
                    "Unresolvable $ref '{pointer}': expected array index, got '{decoded}'"
                )));
            };
            if let Some(next) = arr.get(idx) {
                current = next;
            } else {
                return Err(Error::Config(format!(
                    "Unresolvable $ref '{pointer}': index {idx} out of bounds"
                )));
            }
        } else {
            return Err(Error::Config(format!(
                "Unresolvable $ref '{pointer}': cannot index into non-container"
            )));
        }
    }
    Ok(current)
}

/// Validate and compile a JSON Schema into [`CompiledSchema`].
///
/// # Errors
/// Returns [`Error::Config`] if validation fails or schema structure cannot be compiled.
pub fn compile_json_schema(val: &Value) -> Result<CompiledSchema> {
    compile_json_schema_with_options(val, false)
}

/// Validate and compile a JSON Schema with explicit options (e.g. `ignore_required` for Gate R).
///
/// # Errors
/// Returns [`Error::Config`] if validation fails or schema structure cannot be compiled.
pub fn compile_json_schema_with_options(
    val: &Value,
    ignore_required: bool,
) -> Result<CompiledSchema> {
    validate_json_schema(val)?;
    let root = compile_node(val, val, ignore_required, 0)?;
    Ok(CompiledSchema { root })
}

fn compile_node(
    val: &Value,
    root_doc: &Value,
    ignore_required: bool,
    depth: usize,
) -> Result<SchemaNode> {
    if depth > MAX_REF_RESOLUTION_DEPTH {
        return Err(Error::Config(
            "JSON Schema reference resolution depth exceeded limit (possible cyclic reference)"
                .into(),
        ));
    }

    match val {
        Value::Bool(true) => Ok(SchemaNode::Any),
        Value::Bool(false) => Err(Error::Config(
            "Schema boolean 'false' rejects all JSON".into(),
        )),
        Value::Object(map) => {
            if let Some(ref_str) = map.get(KEY_REF).and_then(Value::as_str) {
                let target = resolve_local_pointer(root_doc, ref_str)?;
                return compile_node(target, root_doc, ignore_required, depth + 1);
            }

            if let Some(all_of_arr) = map.get(KEY_ALL_OF).and_then(Value::as_array) {
                let merged = merge_all_of_schemas(all_of_arr, root_doc, depth)?;
                return compile_node(&merged, root_doc, ignore_required, depth + 1);
            }

            if let Some(any_of_arr) = map.get(KEY_ANY_OF).and_then(Value::as_array) {
                let mut branches = Vec::with_capacity(any_of_arr.len());
                for item in any_of_arr {
                    branches.push(compile_node(item, root_doc, ignore_required, depth + 1)?);
                }
                return Ok(SchemaNode::Union(branches));
            }

            if let Some(one_of_arr) = map.get(KEY_ONE_OF).and_then(Value::as_array) {
                let mut branches = Vec::with_capacity(one_of_arr.len());
                for item in one_of_arr {
                    branches.push(compile_node(item, root_doc, ignore_required, depth + 1)?);
                }
                return Ok(SchemaNode::Union(branches));
            }

            if let Some(type_val) = map.get(KEY_TYPE) {
                match type_val {
                    Value::String(s) => {
                        compile_typed_node(s.as_str(), map, root_doc, ignore_required, depth)
                    }
                    Value::Array(type_arr) => {
                        let mut branches = Vec::with_capacity(type_arr.len());
                        for item in type_arr {
                            if let Some(t_str) = item.as_str() {
                                branches.push(compile_typed_node(
                                    t_str,
                                    map,
                                    root_doc,
                                    ignore_required,
                                    depth,
                                )?);
                            }
                        }
                        Ok(SchemaNode::Union(branches))
                    }
                    _ => Ok(SchemaNode::Any),
                }
            } else if map.contains_key(KEY_PROPERTIES) || map.contains_key(KEY_REQUIRED) {
                compile_object_node(map, root_doc, ignore_required, depth).map(SchemaNode::Object)
            } else if map.contains_key(KEY_ITEMS) || map.contains_key(KEY_PREFIX_ITEMS) {
                compile_array_node(map, root_doc, ignore_required, depth).map(SchemaNode::Array)
            } else if map.contains_key(KEY_ENUM)
                || map.contains_key(KEY_CONST)
                || map.contains_key(KEY_PATTERN)
                || map.contains_key(KEY_FORMAT)
                || map.contains_key(KEY_MIN_LENGTH)
                || map.contains_key(KEY_MAX_LENGTH)
            {
                Ok(SchemaNode::String(compile_string_node(map)))
            } else {
                Ok(SchemaNode::Any)
            }
        }
        _ => Err(Error::Config(
            "JSON Schema root must be an object or boolean".into(),
        )),
    }
}

fn compile_typed_node(
    type_str: &str,
    map: &serde_json::Map<String, Value>,
    root_doc: &Value,
    ignore_required: bool,
    depth: usize,
) -> Result<SchemaNode> {
    match type_str {
        "object" => {
            compile_object_node(map, root_doc, ignore_required, depth).map(SchemaNode::Object)
        }
        "array" => compile_array_node(map, root_doc, ignore_required, depth).map(SchemaNode::Array),
        "string" => Ok(SchemaNode::String(compile_string_node(map))),
        "integer" => Ok(SchemaNode::Integer(compile_integer_node(map))),
        "number" => Ok(SchemaNode::Number(compile_number_node(map))),
        "boolean" => Ok(SchemaNode::Boolean),
        "null" => Ok(SchemaNode::Null),
        "json_object" => Ok(SchemaNode::Object(ObjectSchema {
            properties: Vec::new(),
            required: Vec::new(),
            additional_properties: true,
        })),
        other => Err(Error::Config(format!(
            "Unsupported JSON Schema type: '{other}'"
        ))),
    }
}

fn compile_object_node(
    map: &serde_json::Map<String, Value>,
    root_doc: &Value,
    ignore_required: bool,
    depth: usize,
) -> Result<ObjectSchema> {
    let mut properties = Vec::new();
    if let Some(props_map) = map.get(KEY_PROPERTIES).and_then(Value::as_object) {
        for (k, v) in props_map {
            let compiled_prop = compile_node(v, root_doc, ignore_required, depth + 1)?;
            properties.push((k.clone(), compiled_prop));
        }
    }

    let required = if ignore_required {
        Vec::new()
    } else if let Some(req_arr) = map.get(KEY_REQUIRED).and_then(Value::as_array) {
        let mut reqs = Vec::with_capacity(req_arr.len());
        for item in req_arr {
            if let Some(s) = item.as_str() {
                reqs.push(s.to_owned());
            }
        }
        reqs
    } else {
        Vec::new()
    };

    let additional_properties = !matches!(
        map.get(KEY_ADDITIONAL_PROPERTIES).and_then(Value::as_bool),
        Some(false)
    );

    Ok(ObjectSchema {
        properties,
        required,
        additional_properties,
    })
}

fn compile_array_node(
    map: &serde_json::Map<String, Value>,
    root_doc: &Value,
    ignore_required: bool,
    depth: usize,
) -> Result<ArraySchema> {
    let mut item_node: Option<Box<SchemaNode>> = None;

    if let Some(prefix_items) = map.get(KEY_PREFIX_ITEMS).and_then(Value::as_array) {
        let mut prefix_nodes = Vec::with_capacity(prefix_items.len());
        for item in prefix_items {
            prefix_nodes.push(compile_node(item, root_doc, ignore_required, depth + 1)?);
        }
        if !prefix_nodes.is_empty() {
            item_node = Some(Box::new(SchemaNode::Union(prefix_nodes)));
        }
    }

    if let Some(items_val) = map.get(KEY_ITEMS) {
        match items_val {
            Value::Object(_) | Value::Bool(_) => {
                let compiled = compile_node(items_val, root_doc, ignore_required, depth + 1)?;
                item_node = Some(Box::new(compiled));
            }
            Value::Array(items_arr) => {
                let mut tuple_nodes = Vec::with_capacity(items_arr.len());
                for item in items_arr {
                    tuple_nodes.push(compile_node(item, root_doc, ignore_required, depth + 1)?);
                }
                if !tuple_nodes.is_empty() {
                    item_node = Some(Box::new(SchemaNode::Union(tuple_nodes)));
                }
            }
            _ => {}
        }
    }

    let min_items = map
        .get(KEY_MIN_ITEMS)
        .and_then(Value::as_u64)
        .and_then(u64_to_usize_opt);
    let max_items = map
        .get(KEY_MAX_ITEMS)
        .and_then(Value::as_u64)
        .and_then(u64_to_usize_opt);

    Ok(ArraySchema {
        items: item_node,
        min_items,
        max_items,
    })
}

fn u64_to_usize_opt(u: u64) -> Option<usize> {
    match usize::try_from(u) {
        Ok(v) => Some(v),
        Err(err) => {
            tracing::debug!(error = %err, value = u, "JSON Schema bound exceeds usize");
            None
        }
    }
}

fn compile_string_node(map: &serde_json::Map<String, Value>) -> StringSchema {
    let enum_values = if let Some(arr) = map.get(KEY_ENUM).and_then(Value::as_array) {
        let mut list = Vec::with_capacity(arr.len());
        for item in arr {
            if let Some(s) = item.as_str() {
                list.push(s.to_owned());
            } else {
                list.push(item.to_string());
            }
        }
        Some(list)
    } else {
        None
    };

    let const_value = if let Some(cv) = map.get(KEY_CONST) {
        if let Some(s) = cv.as_str() {
            Some(s.to_owned())
        } else {
            Some(cv.to_string())
        }
    } else {
        None
    };

    let min_length = map
        .get(KEY_MIN_LENGTH)
        .and_then(Value::as_u64)
        .and_then(u64_to_usize_opt);
    let max_length = map
        .get(KEY_MAX_LENGTH)
        .and_then(Value::as_u64)
        .and_then(u64_to_usize_opt);

    StringSchema {
        enum_values,
        const_value,
        min_length,
        max_length,
    }
}

fn compile_integer_node(map: &serde_json::Map<String, Value>) -> IntegerSchema {
    let minimum = map.get(KEY_MINIMUM).and_then(Value::as_i64);
    let maximum = map.get(KEY_MAXIMUM).and_then(Value::as_i64);
    IntegerSchema { minimum, maximum }
}

fn compile_number_node(map: &serde_json::Map<String, Value>) -> NumberSchema {
    let minimum = map.get(KEY_MINIMUM).and_then(Value::as_i64);
    let maximum = map.get(KEY_MAXIMUM).and_then(Value::as_i64);
    NumberSchema { minimum, maximum }
}

/// Merge an array of schemas under `allOf` into a single consolidated schema object.
fn merge_all_of_schemas(schemas: &[Value], root_doc: &Value, depth: usize) -> Result<Value> {
    let mut merged = serde_json::Map::new();

    for item in schemas {
        let resolved = if let Some(ref_str) = item.get(KEY_REF).and_then(Value::as_str) {
            resolve_local_pointer(root_doc, ref_str)?
        } else {
            item
        };

        let Some(item_map) = resolved.as_object() else {
            continue;
        };

        for (k, v) in item_map {
            match k.as_str() {
                KEY_PROPERTIES => {
                    let target_props = merged
                        .entry(KEY_PROPERTIES.to_owned())
                        .or_insert_with(|| Value::Object(serde_json::Map::new()));
                    if let Some(target_map) = target_props.as_object_mut()
                        && let Some(src_map) = v.as_object()
                    {
                        for (prop_k, prop_v) in src_map {
                            target_map.insert(prop_k.clone(), prop_v.clone());
                        }
                    }
                }
                KEY_REQUIRED => {
                    let target_req = merged
                        .entry(KEY_REQUIRED.to_owned())
                        .or_insert_with(|| Value::Array(Vec::new()));
                    if let Some(target_arr) = target_req.as_array_mut()
                        && let Some(src_arr) = v.as_array()
                    {
                        for req_item in src_arr {
                            if !target_arr.contains(req_item) {
                                target_arr.push(req_item.clone());
                            }
                        }
                    }
                }
                KEY_ENUM => {
                    if let Some(existing_enum) = merged.get_mut(KEY_ENUM)
                        && let Some(existing_arr) = existing_enum.as_array_mut()
                        && let Some(src_arr) = v.as_array()
                    {
                        existing_arr.retain(|x| src_arr.contains(x));
                    } else {
                        merged.insert(k.clone(), v.clone());
                    }
                }
                KEY_ADDITIONAL_PROPERTIES => {
                    if matches!(v.as_bool(), Some(false)) {
                        merged.insert(k.clone(), Value::Bool(false));
                    } else if !merged.contains_key(KEY_ADDITIONAL_PROPERTIES) {
                        merged.insert(k.clone(), v.clone());
                    }
                }
                _ => {
                    merged.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
        }
    }

    if depth > 0 {
        tracing::debug!(depth, "merged allOf schemas");
    }

    Ok(Value::Object(merged))
}
