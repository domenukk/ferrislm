#![forbid(unsafe_code)]
//! JSON Schema validator for [`crate::tool::ToolSpec`] (`L72.A.2`).
//!
//! Validates incoming tool call arguments against nested JSON Schema `$ref` (`#/$defs/`,
//! `#/definitions/`), `oneOf`/`anyOf`/`allOf` discriminated unions, scalar types, enums,
//! constants, regex patterns, required object keys, `additionalProperties`, and array bounds.

use crate::{
    tool::{ToolError, ToolSpec},
    types::ToolName,
};

/// Maximum recursion depth when validating nested JSON Schema `$ref`, `oneOf`/`anyOf`, objects, and arrays (`L72.A.2`).
pub const MAX_SCHEMA_VALIDATION_DEPTH: usize = 32;

const SCHEMA_KEY_REF: &str = "$ref";
const SCHEMA_KEY_DEFS: &str = "$defs";
const SCHEMA_KEY_DEFINITIONS: &str = "definitions";
const SCHEMA_KEY_ONE_OF: &str = "oneOf";
const SCHEMA_KEY_ANY_OF: &str = "anyOf";
const SCHEMA_KEY_ALL_OF: &str = "allOf";
const SCHEMA_KEY_TYPE: &str = "type";
const SCHEMA_KEY_ENUM: &str = "enum";
const SCHEMA_KEY_CONST: &str = "const";
const SCHEMA_KEY_PATTERN: &str = "pattern";
const SCHEMA_KEY_REQUIRED: &str = "required";
const SCHEMA_KEY_PROPERTIES: &str = "properties";
const SCHEMA_KEY_ADDITIONAL_PROPERTIES: &str = "additionalProperties";
const SCHEMA_KEY_ITEMS: &str = "items";
const SCHEMA_KEY_MIN_ITEMS: &str = "minItems";
const SCHEMA_KEY_MAX_ITEMS: &str = "maxItems";
const SCHEMA_REF_DEFS_PREFIX: &str = "#/$defs/";
const SCHEMA_REF_DEFINITIONS_PREFIX: &str = "#/definitions/";
const ROOT_FIELD_LABEL: &str = "<root>";
const DISCRIMINATOR_MATCH_SCORE: u8 = 2;
const STRUCTURAL_MATCH_SCORE: u8 = 1;
const TAG_MISMATCH_SCORE: u8 = 0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnionMode {
    OneOf,
    AnyOf,
}

impl ToolSpec {
    pub(crate) fn resolve_schema_ref<'a>(
        name: &ToolName,
        root: &'a serde_json::Value,
        ref_str: &str,
    ) -> Result<&'a serde_json::Value, ToolError> {
        let target = ref_str
            .strip_prefix(SCHEMA_REF_DEFS_PREFIX)
            .and_then(|k| root.get(SCHEMA_KEY_DEFS).and_then(|d| d.get(k)))
            .or_else(|| {
                ref_str
                    .strip_prefix(SCHEMA_REF_DEFINITIONS_PREFIX)
                    .and_then(|k| root.get(SCHEMA_KEY_DEFINITIONS).and_then(|d| d.get(k)))
            });
        target.ok_or_else(|| ToolError::InvalidArgs {
            name: name.clone(),
            reason: format!("unresolved schema $ref: '{ref_str}'"),
        })
    }

    fn score_branch_affinity(
        root: &serde_json::Value,
        branch: &serde_json::Value,
        val: &serde_json::Value,
    ) -> u8 {
        let Some(val_obj) = val.as_object() else {
            return STRUCTURAL_MATCH_SCORE;
        };
        let resolved = branch
            .get(SCHEMA_KEY_REF)
            .and_then(serde_json::Value::as_str)
            .and_then(|r| {
                r.strip_prefix(SCHEMA_REF_DEFS_PREFIX)
                    .and_then(|k| root.get(SCHEMA_KEY_DEFS).and_then(|d| d.get(k)))
                    .or_else(|| {
                        r.strip_prefix(SCHEMA_REF_DEFINITIONS_PREFIX)
                            .and_then(|k| root.get(SCHEMA_KEY_DEFINITIONS).and_then(|d| d.get(k)))
                    })
            })
            .unwrap_or(branch);
        let Some(props_map) = resolved
            .get(SCHEMA_KEY_PROPERTIES)
            .and_then(serde_json::Value::as_object)
        else {
            return STRUCTURAL_MATCH_SCORE;
        };
        let mut saw_discriminator = false;
        for (prop_key, prop_spec) in props_map {
            let expected_tag = prop_spec.get(SCHEMA_KEY_CONST).or_else(|| {
                prop_spec
                    .get(SCHEMA_KEY_ENUM)
                    .and_then(serde_json::Value::as_array)
                    .and_then(|arr| (arr.len() == 1).then(|| arr.first()).flatten())
            });
            if let Some(tag_val) = expected_tag {
                saw_discriminator = true;
                if val_obj.get(prop_key) == Some(tag_val) {
                    return DISCRIMINATOR_MATCH_SCORE;
                }
            }
        }
        if saw_discriminator {
            TAG_MISMATCH_SCORE
        } else {
            STRUCTURAL_MATCH_SCORE
        }
    }

    fn validate_union_branches(
        &self,
        root: &serde_json::Value,
        field_label: &str,
        val: &serde_json::Value,
        branches: &[serde_json::Value],
        mode: UnionMode,
        depth: usize,
    ) -> Result<(), ToolError> {
        let mut matched_count: usize = 0;
        let mut best_err: Option<(u8, ToolError)> = None;
        for branch in branches {
            match self.validate_value_at_depth(root, field_label, val, branch, depth) {
                Ok(()) => {
                    matched_count = matched_count.saturating_add(1);
                    if mode == UnionMode::AnyOf {
                        return Ok(());
                    }
                }
                Err(err) => {
                    if let ToolError::InvalidArgs { ref reason, .. } = err
                        && reason.contains("maximum depth")
                    {
                        return Err(err);
                    }
                    let score = Self::score_branch_affinity(root, branch, val);
                    if best_err
                        .as_ref()
                        .is_none_or(|(best_score, _)| score > *best_score)
                    {
                        best_err = Some((score, err));
                    }
                }
            }
        }
        if matched_count == 1 {
            return Ok(());
        }
        if matched_count > 1 {
            return Err(ToolError::InvalidArgs {
                name: self.name.clone(),
                reason: format!(
                    "argument '{field_label}' matched {matched_count} 'oneOf' schemas, expected exactly 1"
                ),
            });
        }
        best_err.map_or_else(
            || {
                Err(ToolError::InvalidArgs {
                    name: self.name.clone(),
                    reason: format!("argument '{field_label}' did not match any union branch"),
                })
            },
            |(_, err)| Err(err),
        )
    }

    fn validate_required_fields(
        name: &ToolName,
        param_obj: &serde_json::Map<String, serde_json::Value>,
        args_map: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), ToolError> {
        if let Some(req_list) = param_obj
            .get(SCHEMA_KEY_REQUIRED)
            .and_then(serde_json::Value::as_array)
        {
            for item in req_list {
                if let Some(req_key) = item.as_str()
                    && !args_map.contains_key(req_key)
                {
                    let expected_sig = Self::format_schema_signature(name.as_str(), param_obj);
                    return Err(ToolError::InvalidArgs {
                        name: name.clone(),
                        reason: format!(
                            "missing required argument: '{req_key}' (expected: {expected_sig})"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    pub(crate) fn validate_value_at_depth(
        &self,
        root: &serde_json::Value,
        field_label: &str,
        val: &serde_json::Value,
        schema: &serde_json::Value,
        depth: usize,
    ) -> Result<(), ToolError> {
        if depth >= MAX_SCHEMA_VALIDATION_DEPTH {
            return Err(ToolError::InvalidArgs {
                name: self.name.clone(),
                reason: format!(
                    "schema validation exceeded maximum recursion depth ({MAX_SCHEMA_VALIDATION_DEPTH})"
                ),
            });
        }
        if schema.as_bool() == Some(false) {
            return Err(ToolError::InvalidArgs {
                name: self.name.clone(),
                reason: format!("argument '{field_label}' is disallowed by schema"),
            });
        }
        let Some(schema_obj) = schema.as_object() else {
            return Ok(());
        };
        if let Some(ref_str) = schema_obj
            .get(SCHEMA_KEY_REF)
            .and_then(serde_json::Value::as_str)
        {
            let target = Self::resolve_schema_ref(&self.name, root, ref_str)?;
            self.validate_value_at_depth(root, field_label, val, target, depth + 1)?;
        }
        if let Some(all_of) = schema_obj
            .get(SCHEMA_KEY_ALL_OF)
            .and_then(serde_json::Value::as_array)
        {
            for sub in all_of {
                self.validate_value_at_depth(root, field_label, val, sub, depth + 1)?;
            }
        }
        if let Some(one_of) = schema_obj
            .get(SCHEMA_KEY_ONE_OF)
            .and_then(serde_json::Value::as_array)
        {
            self.validate_union_branches(
                root,
                field_label,
                val,
                one_of,
                UnionMode::OneOf,
                depth + 1,
            )?;
        }
        if let Some(any_of) = schema_obj
            .get(SCHEMA_KEY_ANY_OF)
            .and_then(serde_json::Value::as_array)
        {
            self.validate_union_branches(
                root,
                field_label,
                val,
                any_of,
                UnionMode::AnyOf,
                depth + 1,
            )?;
        }
        if let Some(type_val) = schema_obj.get(SCHEMA_KEY_TYPE) {
            if let Some(type_str) = type_val.as_str() {
                Self::validate_type(&self.name, field_label, val, type_str)?;
            } else if let Some(type_arr) = type_val.as_array()
                && !type_arr.iter().any(|t| {
                    t.as_str()
                        .is_some_and(|ts| Self::matches_json_type(val, ts))
                })
            {
                return Err(ToolError::InvalidArgs {
                    name: self.name.clone(),
                    reason: format!(
                        "argument '{field_label}' did not match allowed types {type_arr:?}"
                    ),
                });
            }
        }
        if let Some(enum_list) = schema_obj
            .get(SCHEMA_KEY_ENUM)
            .and_then(serde_json::Value::as_array)
            && !enum_list.contains(val)
        {
            return Err(ToolError::InvalidArgs {
                name: self.name.clone(),
                reason: format!(
                    "argument '{field_label}' has invalid value: not in allowed enum set"
                ),
            });
        }
        if let Some(const_val) = schema_obj.get(SCHEMA_KEY_CONST)
            && val != const_val
        {
            return Err(ToolError::InvalidArgs {
                name: self.name.clone(),
                reason: format!(
                    "argument '{field_label}' did not match required constant (expected {const_val})"
                ),
            });
        }
        if let Some(pattern_str) = schema_obj
            .get(SCHEMA_KEY_PATTERN)
            .and_then(serde_json::Value::as_str)
            && let Some(val_str) = val.as_str()
        {
            let re = regex::Regex::new(pattern_str).map_err(|err| ToolError::InvalidArgs {
                name: self.name.clone(),
                reason: format!("invalid schema regex pattern '{pattern_str}': {err}"),
            })?;
            if !re.is_match(val_str) {
                return Err(ToolError::InvalidArgs {
                    name: self.name.clone(),
                    reason: format!(
                        "argument '{field_label}' value '{val_str}' does not match pattern '{pattern_str}'"
                    ),
                });
            }
        }
        if let Some(args_map) = val.as_object() {
            Self::validate_required_fields(&self.name, schema_obj, args_map)?;
            self.validate_object_properties(root, schema_obj, args_map, depth)?;
        }
        if let Some(arr) = val.as_array() {
            self.validate_array_items(root, field_label, schema_obj, arr, depth)?;
        }
        Ok(())
    }

    fn validate_object_properties(
        &self,
        root: &serde_json::Value,
        schema_obj: &serde_json::Map<String, serde_json::Value>,
        args_map: &serde_json::Map<String, serde_json::Value>,
        depth: usize,
    ) -> Result<(), ToolError> {
        let req_list = schema_obj
            .get(SCHEMA_KEY_REQUIRED)
            .and_then(serde_json::Value::as_array);
        let props_map = schema_obj
            .get(SCHEMA_KEY_PROPERTIES)
            .and_then(serde_json::Value::as_object);
        if let Some(pm) = props_map {
            for (arg_key, arg_val) in args_map {
                let is_required = req_list.is_some_and(|arr| {
                    arr.iter()
                        .any(|item| item.as_str() == Some(arg_key.as_str()))
                });
                if !is_required && arg_val.is_null() {
                    continue;
                }
                if let Some(prop_spec) = pm.get(arg_key) {
                    self.validate_value_at_depth(root, arg_key, arg_val, prop_spec, depth + 1)?;
                }
            }
        }
        if let Some(add_props) = schema_obj.get(SCHEMA_KEY_ADDITIONAL_PROPERTIES) {
            if add_props.as_bool() == Some(false) {
                for key in args_map.keys() {
                    if !props_map.is_some_and(|pm| pm.contains_key(key)) {
                        return Err(ToolError::InvalidArgs {
                            name: self.name.clone(),
                            reason: format!("unexpected additional argument: '{key}'"),
                        });
                    }
                }
            } else if add_props.is_object() {
                for (key, v) in args_map {
                    if !props_map.is_some_and(|pm| pm.contains_key(key)) {
                        self.validate_value_at_depth(root, key, v, add_props, depth + 1)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_array_items(
        &self,
        root: &serde_json::Value,
        field_label: &str,
        schema_obj: &serde_json::Map<String, serde_json::Value>,
        arr: &[serde_json::Value],
        depth: usize,
    ) -> Result<(), ToolError> {
        let len_u64 = arr.len() as u64;
        if let Some(min_items) = schema_obj
            .get(SCHEMA_KEY_MIN_ITEMS)
            .and_then(serde_json::Value::as_u64)
            && len_u64 < min_items
        {
            return Err(ToolError::InvalidArgs {
                name: self.name.clone(),
                reason: format!(
                    "argument '{field_label}' has {len_u64} items, minimum required is {min_items}"
                ),
            });
        }
        if let Some(max_items) = schema_obj
            .get(SCHEMA_KEY_MAX_ITEMS)
            .and_then(serde_json::Value::as_u64)
            && len_u64 > max_items
        {
            return Err(ToolError::InvalidArgs {
                name: self.name.clone(),
                reason: format!(
                    "argument '{field_label}' has {len_u64} items, maximum allowed is {max_items}"
                ),
            });
        }
        if let Some(items_schema) = schema_obj.get(SCHEMA_KEY_ITEMS) {
            for elem in arr {
                self.validate_value_at_depth(root, field_label, elem, items_schema, depth + 1)?;
            }
        }
        Ok(())
    }

    /// Normalizes common small-model argument aliases (e.g. `file` -> `path`, `old_text` -> `old_str`,
    /// `cmd` -> `command`) against this tool's JSON Schema properties.
    #[must_use]
    pub fn normalize_arg_aliases(&self, args: &serde_json::Value) -> serde_json::Value {
        crate::tools::python_bridge::normalize_json_args_aliases(&self.parameters, args)
    }

    /// Formats a concise human- and small-model-readable call signature in canonical parameter order
    /// (e.g. `edit_file(path: string, old_str: string, new_str: string, expected_sha256?: string)`).
    #[must_use]
    pub fn format_call_signature(&self) -> String {
        let Some(param_obj) = self.parameters.as_object() else {
            return format!("{}()", self.name.as_str());
        };
        Self::format_schema_signature(self.name.as_str(), param_obj)
    }

    fn format_schema_signature(
        name: &str,
        param_obj: &serde_json::Map<String, serde_json::Value>,
    ) -> String {
        let schema_val = serde_json::Value::Object(param_obj.clone());
        let ordered_params = crate::tools::python_bridge::extract_schema_param_order(&schema_val);
        let req_set: Vec<&str> = param_obj
            .get(SCHEMA_KEY_REQUIRED)
            .and_then(serde_json::Value::as_array)
            .map_or_else(Vec::new, |arr| {
                arr.iter().filter_map(serde_json::Value::as_str).collect()
            });
        let props_map = param_obj
            .get(SCHEMA_KEY_PROPERTIES)
            .and_then(serde_json::Value::as_object);
        let mut parts = Vec::with_capacity(ordered_params.len());
        for param in ordered_params {
            let is_req = req_set.contains(&param.as_str());
            let prop_type = props_map
                .and_then(|pm| pm.get(&param))
                .and_then(|p| p.get(SCHEMA_KEY_TYPE))
                .map_or("any", |t| {
                    if let Some(s) = t.as_str() {
                        s
                    } else if let Some(arr) = t.as_array() {
                        arr.iter()
                            .filter_map(serde_json::Value::as_str)
                            .find(|&s| s != "null")
                            .unwrap_or("any")
                    } else {
                        "any"
                    }
                });
            if is_req {
                parts.push(format!("{param}: {prop_type}"));
            } else {
                parts.push(format!("{param}?: {prop_type}"));
            }
        }
        format!("{name}({})", parts.join(", "))
    }

    /// Validates an incoming arguments JSON value against this tool specification's schema.
    ///
    /// Automatically normalizes common small-model argument aliases (such as `file` -> `path`,
    /// `old_text` -> `old_str`, `cmd` -> `command`) before validating required and property fields.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError::InvalidArgs`] if validation fails.
    pub fn validate_args(&self, args: &serde_json::Value) -> Result<(), ToolError> {
        if self.parameters.is_null() {
            return Ok(());
        }
        let Some(param_obj) = self.parameters.as_object() else {
            return Ok(());
        };
        if param_obj.is_empty() {
            return Ok(());
        }
        if !args.is_object() {
            return Err(ToolError::InvalidArgs {
                name: self.name.clone(),
                reason: format!(
                    "arguments must be a JSON object (expected: {})",
                    self.format_call_signature()
                ),
            });
        }
        let normalized_args = self.normalize_arg_aliases(args);
        self.validate_value_at_depth(
            &self.parameters,
            ROOT_FIELD_LABEL,
            &normalized_args,
            &self.parameters,
            0,
        )?;
        if self.name.as_str() == crate::TOOL_NAME_MANAGE_TASKS {
            let automaton = crate::parsing::grammar_automaton::ToolArgGrammarAutomaton::compile(
                self.name.as_str(),
                &self.parameters,
            );
            automaton
                .validate_tool_call(&normalized_args)
                .map_err(|rej| ToolError::InvalidArgs {
                    name: self.name.clone(),
                    reason: format!("{rej:?}"),
                })?;
        }
        Ok(())
    }

    fn matches_json_type(arg_val: &serde_json::Value, expected_type: &str) -> bool {
        match expected_type {
            "string" => arg_val.is_string(),
            "number" => arg_val.is_number(),
            "integer" => arg_val.is_i64() || arg_val.is_u64(),
            "boolean" => arg_val.is_boolean(),
            "array" => arg_val.is_array(),
            "object" => arg_val.is_object(),
            "null" => arg_val.is_null(),
            _ => true,
        }
    }

    fn validate_type(
        tool_name: &ToolName,
        arg_key: &str,
        arg_val: &serde_json::Value,
        expected_type: &str,
    ) -> Result<(), ToolError> {
        if Self::matches_json_type(arg_val, expected_type) {
            Ok(())
        } else {
            Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: format!("argument '{arg_key}' expected type '{expected_type}'"),
            })
        }
    }
}
