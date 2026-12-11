#![forbid(unsafe_code)]
//! Pre-compiled [`crate::grammar_automaton::ToolArgGrammarAutomaton`] and vocabulary-level JSON Schema
//! synthesis for constrained `<tool_call>` decoding (`L72.F.6`, `L164.F.1`).
//!
//! Constrains discriminated-union `action` tags, `CompactId` handle prefixes (`^(task|sub|tmr|qst|int|evt)_[0-9a-f]+$`),
//! vocabulary token logits over [`flm_tokenizer::Tokenizer`], and grammar-compiler-ready JSON Schemas.

use std::collections::BTreeSet;

/// Allowed `CompactId` namespace prefixes (`^(task|sub|tmr|qst|int|evt)_[0-9a-f]+$`).
pub const COMPACT_ID_ALLOWED_PREFIXES: &[&str] = &["task_", "sub_", "tmr_", "qst_", "int_", "evt_"];

/// Field names in tool argument schemas that carry `CompactId` handles (`L72.F.6`).
pub const COMPACT_ID_FIELD_NAMES: &[&str] = &[
    "handle_id",
    "task_id",
    "timer_id",
    "subagent_id",
    "question_id",
    "intent_id",
    "subscription_id",
    "handles",
    "wait_for",
];

const SUPPORTED_GRAMMAR_STRING_FORMATS: &[&str] = &["date", "time", "date-time", "uuid"];

/// Maximum character length injected into grammar-sanitized schemas for short identifier, path,
/// and query string properties (`L178.A.1`).
pub const MAX_GRAMMAR_SHORT_STRING_ARG_CHARS: u64 = 512;

/// Maximum character length injected into grammar-sanitized schemas for shell command string
/// properties (`L178.A.1`).
pub const MAX_GRAMMAR_COMMAND_ARG_CHARS: u64 = 2048;

const SHORT_BOUNDED_GRAMMAR_STRING_PROPS: &[&str] = &[
    "query",
    "path",
    "file_path",
    "target_file",
    "pattern",
    "glob",
    "include",
    "exclude",
    "name",
    "role",
    "symbol",
    "url",
    "cwd",
    "workdir",
];

const COMMAND_BOUNDED_GRAMMAR_STRING_PROPS: &[&str] = &["command", "cmd"];

const SCHEMA_KW_TYPE: &str = "type";
const SCHEMA_KW_STRING: &str = "string";
const SCHEMA_KW_MAX_LENGTH: &str = "maxLength";
const SCHEMA_KW_ENUM: &str = "enum";
const SCHEMA_KW_CONST: &str = "const";
const SCHEMA_KW_ANY_OF: &str = "anyOf";
const SCHEMA_KW_ONE_OF: &str = "oneOf";

/// Active field context during autoregressive `<tool_call>` token decoding (`L72.F.6`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarDecodeField<'a> {
    /// Decoding the string value of the discriminated-union `"action"` property with `current_prefix`.
    ActionTag {
        /// Already-emitted prefix inside the JSON string literal for `"action"`.
        current_prefix: &'a str,
    },
    /// Decoding a `CompactId` handle string (`^(task|sub|tmr|qst|int|evt)_[0-9a-f]+$`) with `current_prefix`.
    CompactHandleId {
        /// Already-emitted prefix inside the JSON string literal for a handle ID field.
        current_prefix: &'a str,
    },
}

/// Structured rejection reason when a candidate `<tool_call>` violates [`ToolArgGrammarAutomaton`] (`L72.F.6`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarRejection {
    /// Candidate `action` tag is not in the tool's discriminated-union enum set.
    InvalidActionTag {
        /// Tool wire name.
        tool_name: String,
        /// Rejected `action` value.
        invalid_action: String,
        /// Permitted `action` values.
        allowed_actions: Vec<String>,
    },
    /// Candidate handle ID violates `^(task|sub|tmr|qst|int|evt)_[0-9a-f]+$`.
    MalformedCompactId {
        /// Tool wire name.
        tool_name: String,
        /// Field name containing the malformed handle ID.
        field_name: String,
        /// Rejected handle ID string.
        malformed_id: String,
    },
}

/// Pre-compiled grammar automaton cached inside `OnceLock` on [`crate::tool::ToolSpec`] (`L72.F.6`, `L164.F.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolArgGrammarAutomaton {
    tool_name: String,
    allowed_actions: Vec<String>,
    compact_id_fields: BTreeSet<String>,
    required_fields: BTreeSet<String>,
}

impl ToolArgGrammarAutomaton {
    /// Compiles a [`ToolArgGrammarAutomaton`] generically from a tool's wire name and JSON Schema (`L72.F.6`, `L164.F.1`).
    #[must_use]
    pub fn compile(tool_name: &str, schema: &serde_json::Value) -> Self {
        let mut actions_set = BTreeSet::new();
        let mut compact_id_fields = BTreeSet::new();
        let mut required_fields = BTreeSet::new();

        if let Some(req_arr) = schema.get("required").and_then(serde_json::Value::as_array) {
            for item in req_arr {
                if let Some(s) = item.as_str() {
                    required_fields.insert(s.to_owned());
                }
            }
        }

        extract_actions_and_handle_fields(schema, &mut actions_set, &mut compact_id_fields);

        Self {
            tool_name: tool_name.to_owned(),
            allowed_actions: actions_set.into_iter().collect(),
            compact_id_fields,
            required_fields,
        }
    }

    /// Returns the tool wire name.
    #[must_use]
    pub fn tool_name(&self) -> &str {
        &self.tool_name
    }

    /// Returns the sorted list of allowed `action` enum values for this tool (empty if unconstrained).
    #[must_use]
    pub fn allowed_actions(&self) -> &[String] {
        &self.allowed_actions
    }

    /// Returns the set of schema property names constrained to `CompactId` syntax.
    #[must_use]
    pub const fn compact_id_fields(&self) -> &BTreeSet<String> {
        &self.compact_id_fields
    }

    /// Returns the set of top-level required property names declared by the schema.
    #[must_use]
    pub const fn required_fields(&self) -> &BTreeSet<String> {
        &self.required_fields
    }

    /// Returns `true` if `candidate_id` matches `^(task|sub|tmr|qst|int|evt)_[0-9a-f]+$` (`L72.F.6`).
    #[must_use]
    pub fn is_valid_compact_id(candidate_id: &str) -> bool {
        let Some(hex_tail) = COMPACT_ID_ALLOWED_PREFIXES
            .iter()
            .find_map(|prefix| candidate_id.strip_prefix(prefix))
        else {
            return false;
        };
        !hex_tail.is_empty()
            && hex_tail
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }

    /// Returns `true` if `partial_id` is a valid prefix of `^(task|sub|tmr|qst|int|evt)_[0-9a-f]+$`
    /// during streaming token-by-token `<tool_call>` generation (`L72.F.6`).
    #[must_use]
    pub fn is_valid_compact_id_prefix(partial_id: &str) -> bool {
        if partial_id.is_empty() {
            return true;
        }
        for &prefix in COMPACT_ID_ALLOWED_PREFIXES {
            if prefix.starts_with(partial_id) {
                return true;
            }
            if let Some(hex_tail) = partial_id.strip_prefix(prefix) {
                return hex_tail
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
            }
        }
        false
    }

    /// Returns `true` if `candidate_action` is permitted by this tool's `action` enum constraint.
    #[must_use]
    pub fn is_action_allowed(&self, candidate_action: &str) -> bool {
        self.allowed_actions.is_empty()
            || self
                .allowed_actions
                .iter()
                .any(|allowed| allowed == candidate_action)
    }

    /// Returns `true` if `partial_action` is a valid prefix of at least one permitted `action` variant.
    #[must_use]
    pub fn is_action_prefix_allowed(&self, partial_action: &str) -> bool {
        self.allowed_actions.is_empty()
            || self
                .allowed_actions
                .iter()
                .any(|allowed| allowed.starts_with(partial_action))
    }

    /// Returns `true` if emitting `token_str` next is valid under `field` (`L72.F.6`, `L164.F.1`).
    #[must_use]
    pub fn is_token_piece_allowed(&self, field: &GrammarDecodeField<'_>, token_str: &str) -> bool {
        if token_str.is_empty() {
            return false;
        }
        match field {
            GrammarDecodeField::ActionTag { current_prefix } => {
                let combined = format!("{current_prefix}{token_str}");
                if let Some(stripped) = combined.strip_suffix('"') {
                    !stripped.contains('"') && self.is_action_allowed(stripped)
                } else {
                    !combined.contains('"') && self.is_action_prefix_allowed(&combined)
                }
            }
            GrammarDecodeField::CompactHandleId { current_prefix } => {
                let combined = format!("{current_prefix}{token_str}");
                if let Some(stripped) = combined.strip_suffix('"') {
                    !stripped.contains('"') && Self::is_valid_compact_id(stripped)
                } else {
                    !combined.contains('"') && Self::is_valid_compact_id_prefix(&combined)
                }
            }
        }
    }

    /// Evaluates a slice of candidate next-token strings under `field` and returns a boolean logit
    /// mask (`true` = allowed to emit, `false` = masked to `-inf` before emission) (`L72.F.6`).
    #[must_use]
    pub fn mask_token_candidates(
        &self,
        field: &GrammarDecodeField<'_>,
        candidate_tokens: &[&str],
    ) -> Vec<bool> {
        candidate_tokens
            .iter()
            .map(|token_str| self.is_token_piece_allowed(field, token_str))
            .collect()
    }

    /// Applies a vocabulary-level logit mask in place over `logits` using `tokenizer`, setting any
    /// vocabulary token whose decoded piece violates `field` to `f32::NEG_INFINITY` (`L164.F.1`).
    ///
    /// Returns the number of vocabulary tokens that remain unmasked.
    pub fn mask_vocab_logits(
        &self,
        field: &GrammarDecodeField<'_>,
        tokenizer: &dyn flm_tokenizer::Tokenizer,
        logits: &mut [f32],
    ) -> usize {
        let vocab_limit = tokenizer.vocab_size().min(logits.len());
        let mut allowed_count = 0usize;
        for (idx, logit_slot) in logits.iter_mut().enumerate().take(vocab_limit) {
            let Ok(tok_id) = u32::try_from(idx) else {
                *logit_slot = f32::NEG_INFINITY;
                continue;
            };
            if tokenizer.is_eos(tok_id) {
                *logit_slot = f32::NEG_INFINITY;
                continue;
            }
            let allowed = match tokenizer.decode(&[tok_id], false) {
                Ok(piece) => self.is_token_piece_allowed(field, &piece),
                Err(err) => {
                    tracing::trace!(tok_id, error = %err, "failed to decode token piece for grammar logit mask");
                    false
                }
            };
            if allowed {
                allowed_count += 1;
            } else {
                *logit_slot = f32::NEG_INFINITY;
            }
        }
        for trailing in logits.iter_mut().skip(vocab_limit) {
            *trailing = f32::NEG_INFINITY;
        }
        allowed_count
    }

    /// Synthesizes a grammar-compiler-ready JSON Schema for this tool's arguments (`L164.F.1`).
    #[must_use]
    pub fn to_json_schema(&self, parameters: &serde_json::Value) -> serde_json::Value {
        #[derive(serde::Serialize)]
        struct ActionStringEnumSchema<'a> {
            #[serde(rename = "type")]
            schema_type: &'static str,
            #[serde(rename = "enum")]
            enum_values: &'a [String],
        }

        let mut sanitized = sanitize_schema_for_grammar_compiler(parameters);
        if let Some(obj) = sanitized.as_object_mut() {
            if !self.allowed_actions.is_empty()
                && !obj.contains_key("oneOf")
                && !obj.contains_key("anyOf")
            {
                let props = obj
                    .entry("properties")
                    .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
                if let Some(props_map) = props.as_object_mut() {
                    let action_schema = ActionStringEnumSchema {
                        schema_type: "string",
                        enum_values: &self.allowed_actions,
                    };
                    match serde_json::to_value(&action_schema) {
                        Ok(val) => {
                            props_map.insert("action".to_owned(), val);
                        }
                        Err(err) => {
                            tracing::error!(
                                error = %err,
                                "failed serializing grammar action enum schema"
                            );
                        }
                    }
                }
            }
            if !self.required_fields.is_empty() && !obj.contains_key("required") {
                let req_vec: Vec<&String> = self.required_fields.iter().collect();
                match serde_json::to_value(&req_vec) {
                    Ok(val) => {
                        obj.insert("required".to_owned(), val);
                    }
                    Err(err) => {
                        tracing::error!(
                            error = %err,
                            "failed serializing grammar required_fields list"
                        );
                    }
                }
            }
        }
        sanitized
    }

    /// Validates a decoded JSON argument object against this automaton's `action` and `CompactId`
    /// constraints (`L72.F.6`, `L164.F.1`).
    ///
    /// # Errors
    /// Returns [`GrammarRejection`] if `action` is not in `allowed_actions` or any handle ID field
    /// violates `^(task|sub|tmr|qst|int|evt)_[0-9a-f]+$`.
    pub fn validate_tool_call(&self, args: &serde_json::Value) -> Result<(), GrammarRejection> {
        let Some(obj) = args.as_object() else {
            return Ok(());
        };

        if !self.allowed_actions.is_empty()
            && let Some(action_val) = obj.get("action").and_then(|v| v.as_str())
            && !self.is_action_allowed(action_val)
        {
            return Err(GrammarRejection::InvalidActionTag {
                tool_name: self.tool_name.clone(),
                invalid_action: action_val.to_owned(),
                allowed_actions: self.allowed_actions.clone(),
            });
        }

        for (field_name, val) in obj {
            let is_handle_field = self.compact_id_fields.contains(field_name)
                || (!self.compact_id_fields.is_empty()
                    && COMPACT_ID_FIELD_NAMES.contains(&field_name.as_str()));
            if !is_handle_field {
                continue;
            }
            if let Some(s) = val.as_str() {
                if !Self::is_valid_compact_id(s) {
                    return Err(GrammarRejection::MalformedCompactId {
                        tool_name: self.tool_name.clone(),
                        field_name: field_name.clone(),
                        malformed_id: s.to_owned(),
                    });
                }
            } else if let Some(arr) = val.as_array() {
                for item in arr {
                    if let Some(s) = item.as_str()
                        && !Self::is_valid_compact_id(s)
                    {
                        return Err(GrammarRejection::MalformedCompactId {
                            tool_name: self.tool_name.clone(),
                            field_name: field_name.clone(),
                            malformed_id: s.to_owned(),
                        });
                    }
                }
            }
        }

        Ok(())
    }
}

/// Sanitizes a JSON Schema so it contains only keywords and string formats supported by
/// `flm_engine::SchemaConstraint::from_str` (`L164.F.1`).
#[must_use]
pub fn sanitize_schema_for_grammar_compiler(schema: &serde_json::Value) -> serde_json::Value {
    let defs = match schema
        .as_object()
        .and_then(|m| m.get("definitions").or_else(|| m.get("$defs")))
        .and_then(serde_json::Value::as_object)
    {
        Some(map) => map.clone(),
        None => serde_json::Map::new(),
    };
    sanitize_grammar_node(schema, &defs, 0)
}

/// Builds a grammar-compiler-ready JSON Schema for a `<tool_call>` JSON payload `{"name": ..., "arguments": ...}`
/// across all `tools` (`L164.F.1`).
#[must_use]
pub fn build_tools_envelope_json_schema(
    tools: &[crate::tool::ToolSpec],
) -> Option<serde_json::Value> {
    #[derive(serde::Serialize)]
    struct ToolNameConstSchema<'a> {
        #[serde(rename = "type")]
        schema_type: &'static str,
        #[serde(rename = "const")]
        const_value: &'a str,
    }

    #[derive(serde::Serialize)]
    struct ToolEnvelopePropertiesSchema<'a> {
        name: ToolNameConstSchema<'a>,
        arguments: serde_json::Value,
    }

    #[derive(serde::Serialize)]
    struct ToolEnvelopeBranchSchema<'a> {
        #[serde(rename = "type")]
        schema_type: &'static str,
        properties: ToolEnvelopePropertiesSchema<'a>,
        required: [&'static str; 2],
        #[serde(rename = "additionalProperties")]
        additional_properties: bool,
    }

    #[derive(serde::Serialize)]
    struct ToolsOneOfEnvelopeSchema {
        #[serde(rename = "oneOf")]
        one_of: Vec<serde_json::Value>,
    }

    if tools.is_empty() {
        return None;
    }
    let branches: Vec<serde_json::Value> = tools
        .iter()
        .filter_map(|tool| {
            let arg_schema = tool.grammar_automaton().to_json_schema(&tool.parameters);
            let branch = ToolEnvelopeBranchSchema {
                schema_type: "object",
                properties: ToolEnvelopePropertiesSchema {
                    name: ToolNameConstSchema {
                        schema_type: "string",
                        const_value: tool.name.as_str(),
                    },
                    arguments: arg_schema,
                },
                required: ["name", "arguments"],
                additional_properties: false,
            };
            match serde_json::to_value(&branch) {
                Ok(val) => Some(val),
                Err(err) => {
                    tracing::error!(error = %err, tool = %tool.name, "failed serializing ToolEnvelopeBranchSchema");
                    None
                }
            }
        })
        .collect();
    if branches.len() == 1 {
        branches.into_iter().next()
    } else {
        match serde_json::to_value(&ToolsOneOfEnvelopeSchema { one_of: branches }) {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::error!(error = %err, "failed serializing ToolsOneOfEnvelopeSchema");
                None
            }
        }
    }
}

/// Builds the grammar-compiler-ready JSON Schema for `tools` and `tool_choice` (`L164.F.1`).
///
/// - `Some(ToolChoice::Named(name))`: returns the sanitized parameter schema for `name`.
/// - `Some(ToolChoice::Required)`: returns the single tool's parameter schema when `tools.len() == 1`,
///   or the discriminated `{"name", "arguments"}` union schema when `tools.len() > 1`.
/// - `None | Some(ToolChoice::Auto | ToolChoice::None)`: returns `None` so mixed free-text + `<tool_call>`
///   generation stays unconstrained until a tool choice or explicit `grammar_schema` is set.
#[must_use]
pub fn build_tool_call_json_schema(
    tools: &[crate::tool::ToolSpec],
    tool_choice: Option<&crate::backend::ToolChoice>,
) -> Option<serde_json::Value> {
    match tool_choice? {
        crate::backend::ToolChoice::Named(name) => tools
            .iter()
            .find(|t| t.name.as_str() == name.as_str())
            .map(|t| t.grammar_automaton().to_json_schema(&t.parameters)),
        crate::backend::ToolChoice::Required => {
            if tools.len() == 1 {
                tools
                    .first()
                    .map(|t| t.grammar_automaton().to_json_schema(&t.parameters))
            } else {
                build_tools_envelope_json_schema(tools)
            }
        }
        crate::backend::ToolChoice::Auto | crate::backend::ToolChoice::None => None,
    }
}

fn grammar_string_max_length_for_property(prop_name: &str) -> Option<u64> {
    if SHORT_BOUNDED_GRAMMAR_STRING_PROPS.contains(&prop_name) {
        Some(MAX_GRAMMAR_SHORT_STRING_ARG_CHARS)
    } else if COMMAND_BOUNDED_GRAMMAR_STRING_PROPS.contains(&prop_name) {
        Some(MAX_GRAMMAR_COMMAND_ARG_CHARS)
    } else {
        None
    }
}

fn apply_grammar_string_max_length(schema: &mut serde_json::Value, cap: u64) {
    let Some(map) = schema.as_object_mut() else {
        return;
    };
    if map.contains_key(SCHEMA_KW_MAX_LENGTH)
        || map.contains_key(SCHEMA_KW_ENUM)
        || map.contains_key(SCHEMA_KW_CONST)
    {
        return;
    }
    let is_string_type = match map.get(SCHEMA_KW_TYPE) {
        Some(serde_json::Value::String(t)) => t == SCHEMA_KW_STRING,
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .any(|item| item.as_str() == Some(SCHEMA_KW_STRING)),
        _ => false,
    };
    if is_string_type {
        map.insert(
            SCHEMA_KW_MAX_LENGTH.to_owned(),
            serde_json::Value::Number(serde_json::Number::from(cap)),
        );
        return;
    }
    for branch_kw in [SCHEMA_KW_ANY_OF, SCHEMA_KW_ONE_OF] {
        if let Some(branches) = map
            .get_mut(branch_kw)
            .and_then(serde_json::Value::as_array_mut)
        {
            for branch in branches {
                apply_grammar_string_max_length(branch, cap);
            }
        }
    }
}

fn sanitize_grammar_node(
    schema: &serde_json::Value,
    defs: &serde_json::Map<String, serde_json::Value>,
    depth: usize,
) -> serde_json::Value {
    use serde_json::{Map, Value};
    if depth > 12 {
        #[derive(serde::Serialize)]
        struct FallbackObjectTypeSchema {
            #[serde(rename = "type")]
            schema_type: &'static str,
        }
        return serde_json::to_value(FallbackObjectTypeSchema {
            schema_type: "object",
        })
        .unwrap_or_else(|err| {
            tracing::error!(error = %err, "failed serializing FallbackObjectTypeSchema");
            Value::Object(Map::new())
        });
    }
    match schema {
        Value::Object(map) => {
            if let Some(ref_str) = map.get("$ref").and_then(Value::as_str) {
                let def_name = ref_str
                    .strip_prefix("#/definitions/")
                    .or_else(|| ref_str.strip_prefix("#/$defs/"))
                    .unwrap_or(ref_str);
                if let Some(target_def) = defs.get(def_name) {
                    return sanitize_grammar_node(target_def, defs, depth + 1);
                }
            }
            let mut out = Map::new();
            for (k, v) in map {
                let allowed_kw = matches!(
                    k.as_str(),
                    "type"
                        | "properties"
                        | "required"
                        | "additionalProperties"
                        | "items"
                        | "prefixItems"
                        | "minItems"
                        | "maxItems"
                        | "enum"
                        | "const"
                        | "anyOf"
                        | "oneOf"
                        | "allOf"
                        | "minLength"
                        | "maxLength"
                        | "minimum"
                        | "maximum"
                        | "pattern"
                        | "format"
                );
                if !allowed_kw {
                    continue;
                }
                if k == "format" {
                    if let Some(fmt_str) = v.as_str()
                        && SUPPORTED_GRAMMAR_STRING_FORMATS.contains(&fmt_str)
                    {
                        out.insert(k.clone(), v.clone());
                    }
                    continue;
                }
                if k == "properties"
                    && let Some(props_obj) = v.as_object()
                {
                    let mut clean_props = Map::new();
                    for (prop_name, prop_schema) in props_obj {
                        let mut sanitized_prop =
                            sanitize_grammar_node(prop_schema, defs, depth + 1);
                        if let Some(cap) = grammar_string_max_length_for_property(prop_name) {
                            apply_grammar_string_max_length(&mut sanitized_prop, cap);
                        }
                        clean_props.insert(prop_name.clone(), sanitized_prop);
                    }
                    out.insert(k.clone(), Value::Object(clean_props));
                } else {
                    out.insert(k.clone(), sanitize_grammar_node(v, defs, depth + 1));
                }
            }
            if !out.contains_key("type")
                && !out.contains_key("oneOf")
                && !out.contains_key("anyOf")
                && !out.contains_key("allOf")
                && !out.contains_key("enum")
                && !out.contains_key("const")
            {
                out.insert("type".to_owned(), Value::String("object".to_owned()));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|i| sanitize_grammar_node(i, defs, depth + 1))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn property_has_compact_id_pattern(prop_schema: &serde_json::Value) -> bool {
    let check_pat = |pat: &str| {
        pat.contains("[0-9a-f]")
            && (pat.contains("(task|sub|tmr|qst|int|evt)_")
                || COMPACT_ID_ALLOWED_PREFIXES
                    .iter()
                    .any(|prefix| pat.contains(prefix)))
    };
    if let Some(pat) = prop_schema
        .get("pattern")
        .and_then(serde_json::Value::as_str)
        && check_pat(pat)
    {
        return true;
    }
    if let Some(items) = prop_schema.get("items")
        && let Some(pat) = items.get("pattern").and_then(serde_json::Value::as_str)
        && check_pat(pat)
    {
        return true;
    }
    false
}

fn extract_actions_and_handle_fields(
    schema: &serde_json::Value,
    actions: &mut BTreeSet<String>,
    compact_id_fields: &mut BTreeSet<String>,
) {
    if let Some(props) = schema.get("properties").and_then(|v| v.as_object()) {
        if let Some(action_prop) = props.get("action") {
            if let Some(enum_arr) = action_prop.get("enum").and_then(|v| v.as_array()) {
                for item in enum_arr {
                    if let Some(s) = item.as_str() {
                        actions.insert(s.to_owned());
                    }
                }
            }
            if let Some(const_str) = action_prop.get("const").and_then(|v| v.as_str()) {
                actions.insert(const_str.to_owned());
            }
        }
        for (prop_name, prop_schema) in props {
            if COMPACT_ID_FIELD_NAMES.contains(&prop_name.as_str())
                || property_has_compact_id_pattern(prop_schema)
            {
                compact_id_fields.insert(prop_name.clone());
            }
        }
    }

    for branch_key in ["oneOf", "anyOf", "allOf"] {
        if let Some(branches) = schema.get(branch_key).and_then(|v| v.as_array()) {
            for branch in branches {
                extract_actions_and_handle_fields(branch, actions, compact_id_fields);
            }
        }
    }

    for defs_key in ["$defs", "definitions"] {
        if let Some(defs) = schema.get(defs_key).and_then(|v| v.as_object()) {
            for def_val in defs.values() {
                extract_actions_and_handle_fields(def_val, actions, compact_id_fields);
            }
        }
    }
}
