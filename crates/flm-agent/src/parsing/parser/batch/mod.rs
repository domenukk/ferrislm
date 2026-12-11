//! Non-streaming batch tool call parsing and extraction.
//!
//! [`parse_tool_calls_outcome`] is the typed entry point: every `<tool_call>` block either becomes a
//! [`ParsedToolCall`] or a [`MalformedToolCall`] carrying a [`MalformedToolCallReason`]; nothing is
//! dropped silently (`L164.B.1`).

use serde::{Deserialize, Serialize};

pub use super::template_analyzer::parse_tool_calls_with_spec;
use crate::{
    parser::{
        ParsedToolCall, TAG_ARG_KEY_END, TAG_ARG_KEY_START, TAG_ARG_VALUE_END, TAG_ARG_VALUE_START,
        TAG_MINICPM_FUNC_END, TAG_MINICPM_FUNC_START, TAG_TOOL_ASSISTANTSP_START,
        TAG_TOOL_CALL_END, TAG_TOOL_CALL_START, TAG_TOOL_CODE_START,
        dialects::{
            TAG_DEEPSEEK_TOOL_CALL_BEGIN, TAG_DEEPSEEK_TOOL_CALL_END,
            TAG_DEEPSEEK_TOOL_CALLS_BEGIN, TAG_DEEPSEEK_TOOL_CALLS_END, TAG_DEEPSEEK_TOOL_SEP,
            TAG_GEMMA4_TOOL_CALL_END, TAG_GEMMA4_TOOL_CALL_START, TAG_MINISTRAL_TOOL_CALLS,
            find_balanced_json_array_end, parse_deepseek3_tool_call_body,
            parse_gemma4_tool_call_body, parse_ministral_tool_calls_body, strip_think_tags,
        },
        gcml::{
            GcmlInvokeParseOutcome, TAG_GCML_INVOKE_CLOSE, TAG_GCML_INVOKE_OPEN_PREFIX,
            TAG_GCML_TOOL_CALLS_CLOSE, TAG_GCML_TOOL_CALLS_OPEN, extract_gcml_candidate_name,
            parse_gcml_invoke_outcome,
        },
        json_repair::{
            ArgumentsOutcome, extract_arguments_str, extract_name_from_raw,
            is_valid_or_namespaced_tool_name, parse_arguments_outcome,
            parse_nameless_xml_args_string_map, repair_json, strip_fences,
        },
    },
    types::ToolCallId,
};

/// Prefix of the positional tool call IDs (`call_<index>`) assigned by [`parse_tool_calls`].
pub const POSITIONAL_TOOL_CALL_ID_PREFIX: &str = "call_";

/// Maximum bytes of the offending raw block retained in [`MalformedToolCall::raw_excerpt`].
pub const MALFORMED_TOOL_CALL_EXCERPT_MAX_BYTES: usize = 256;

const JSON_OBJECT_START: char = '{';
const JSON_OBJECT_END: char = '}';
const KEY_NAME: &str = "name";
const KEY_TOOL_NAME: &str = "tool_name";
const KEY_ARGUMENTS: &str = "arguments";
const KEY_PARAMETERS: &str = "parameters";
const KEY_COMMAND: &str = "command";
const KEY_REQUIRED: &str = "required";
const TAG_PARAMETER_EQ_PREFIX: &str = "<parameter=";
const TAG_PARAMETER_SIMPLE_START: &str = "<parameter>";
const TAG_PARAMETER_END: &str = "</parameter>";
const EMPTY_STR: &str = "";
const GEMMA4_CALL_PREFIX: &str = "call:";
const DEEPSEEK_FUNC_PREFIX: &str = "function";
const FENCE_JSON_START: &str = "```json";
const FENCE_TRIPLE_BACKTICK: &str = "```";
const JSON_QUOTED_KEY_NAME: &str = "\"name\"";
const JSON_COLON_CHAR: char = ':';
const JSON_QUOTE_CHAR: char = '"';

/// Why a `<tool_call>` block could not be turned into an executable [`ParsedToolCall`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MalformedToolCallReason {
    /// No tool name could be extracted from the block.
    MissingName,
    /// The arguments payload is not valid JSON even after repair.
    UnparseableArguments,
    /// The arguments payload parsed, but is not a JSON object.
    ArgumentsNotObject,
    /// Generation entered degenerate repetition inside an unclosed tool call block.
    DegenerateRepetition,
}

impl MalformedToolCallReason {
    /// Stable machine-readable identifier of the reason.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MissingName => "missing_name",
            Self::UnparseableArguments => "unparseable_arguments",
            Self::ArgumentsNotObject => "arguments_not_object",
            Self::DegenerateRepetition => "degenerate_repetition",
        }
    }
}

/// A `<tool_call>` block the model emitted that could not be parsed into a tool invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MalformedToolCall {
    /// Tool name, when one could be extracted before the failure.
    pub name: Option<String>,
    /// Typed failure classification.
    pub reason: MalformedToolCallReason,
    /// Bounded excerpt ([`MALFORMED_TOOL_CALL_EXCERPT_MAX_BYTES`]) of the offending raw block.
    pub raw_excerpt: String,
}

impl MalformedToolCall {
    pub(crate) fn new(name: Option<String>, reason: MalformedToolCallReason, raw: &str) -> Self {
        Self {
            name,
            reason,
            raw_excerpt: bounded_excerpt(raw.trim()).to_owned(),
        }
    }

    /// Constructs a [`MalformedToolCall`] for an unclosed `<tool_call>` block aborted by
    /// degenerate repetition detection (`L178.A.1`).
    #[must_use]
    pub fn from_degenerate_repetition(name: Option<String>, raw_excerpt: &str) -> Self {
        Self::new(
            name,
            MalformedToolCallReason::DegenerateRepetition,
            raw_excerpt,
        )
    }
}

/// Typed result of parsing a complete assistant turn for tool calls.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ToolCallParse {
    /// Assistant text with tool call blocks and thinking removed.
    pub clean_text: String,
    /// Well-formed tool calls in emission order.
    pub calls: Vec<ParsedToolCall>,
    /// Tool call blocks that could not be parsed, in emission order.
    pub malformed: Vec<MalformedToolCall>,
}

impl ToolCallParse {
    /// When a compact model emits a standalone JSON arguments object without `<tool_call>` tags
    /// and the active turn has a single candidate tool whose schema validates those arguments,
    /// promotes the JSON object into a [`ParsedToolCall`].
    pub fn try_parse_single_tool_json_fallback(
        &mut self,
        single_spec: &crate::tool::ToolSpec,
        id: ToolCallId,
    ) {
        if !self.calls.is_empty() || !self.malformed.is_empty() {
            return;
        }
        let unfenced = strip_fences(self.clean_text.trim()).trim();
        if unfenced.starts_with(JSON_OBJECT_START)
            && unfenced.ends_with(JSON_OBJECT_END)
            && let Ok(mut val) = serde_json::from_str::<serde_json::Value>(unfenced)
            && let Some(obj) = val.as_object_mut()
            && !obj.is_empty()
        {
            let req_list = single_spec
                .parameters
                .get(KEY_REQUIRED)
                .and_then(serde_json::Value::as_array);
            obj.retain(|k, v| {
                let is_req = req_list
                    .is_some_and(|arr| arr.iter().any(|item| item.as_str() == Some(k.as_str())));
                is_req || (!v.is_null() && v.as_str() != Some(EMPTY_STR))
            });
            if !val.as_object().is_none_or(serde_json::Map::is_empty)
                && matches!(single_spec.validate_args(&val), Ok(()))
            {
                let args_str = val.to_string();
                self.calls.push(ParsedToolCall {
                    id,
                    index: 0,
                    name: single_spec.name.as_str().to_owned(),
                    arguments_raw: args_str,
                    arguments: val,
                    was_repaired: true,
                });
                self.clean_text.clear();
            }
        }
    }

    /// Attempts to recover tool calls with missing or corrupted tool names when their JSON
    /// arguments uniquely match a single [`crate::tool::ToolSpec`] in `active_specs`.
    pub fn try_recover_unmatched_tool_calls(
        &mut self,
        active_specs: &[crate::tool::ToolSpec],
        start_index: usize,
        allocate_id: ToolCallIdAllocator<'_>,
    ) {
        self.try_recover_unmatched_tool_calls_preserving(
            active_specs,
            &|_name| false,
            start_index,
            allocate_id,
        );
    }

    /// Like [`Self::try_recover_unmatched_tool_calls`], while preserving any emitted `call.name`
    /// that is already a registered tool in `registry` (`L172.C.3` KV-prefix stability).
    pub fn try_recover_unmatched_tool_calls_with_registry(
        &mut self,
        active_specs: &[crate::tool::ToolSpec],
        registry: &crate::registry::ToolRegistry,
        start_index: usize,
        allocate_id: ToolCallIdAllocator<'_>,
    ) {
        self.try_recover_unmatched_tool_calls_preserving(
            active_specs,
            &|name| {
                crate::types::ToolName::try_new(name)
                    .is_ok_and(|tool_name| registry.has_tool(&tool_name))
            },
            start_index,
            allocate_id,
        );
    }

    fn try_recover_unmatched_tool_calls_preserving(
        &mut self,
        active_specs: &[crate::tool::ToolSpec],
        is_registered_tool: &dyn Fn(&str) -> bool,
        start_index: usize,
        allocate_id: ToolCallIdAllocator<'_>,
    ) {
        if active_specs.is_empty() {
            return;
        }
        let is_valid_name = |name: &str| {
            active_specs.iter().any(|s| s.name.as_str() == name) || is_registered_tool(name)
        };
        for call in &mut self.calls {
            let trimmed = call
                .name
                .trim_matches(|c: char| c.is_whitespace() || matches!(c, '`' | '"' | '\''));
            if trimmed != call.name && crate::types::ToolName::try_new(trimmed).is_ok() {
                call.name = trimmed.to_owned();
                call.was_repaired = true;
            }
            if !is_valid_name(&call.name) {
                let mut matched_suffix: Option<&crate::types::ToolName> = None;
                for spec in active_specs {
                    let s_name = spec.name.as_str();
                    if let Some(prefix) = call.name.strip_suffix(s_name)
                        && prefix.ends_with(['_', '.', ':', '/'])
                        && spec.validate_args(&call.arguments).is_ok()
                    {
                        matched_suffix = Some(&spec.name);
                        break;
                    }
                }
                if let Some(inferred) = matched_suffix {
                    inferred.as_str().clone_into(&mut call.name);
                    call.was_repaired = true;
                } else if let Some(alias_target) =
                    crate::sdk::config::BuiltinTools::resolve_model_tool_candidates(&call.name)
                        .iter()
                        .copied()
                        .find(|&cand| active_specs.iter().any(|s| s.name.as_str() == cand))
                        .or_else(|| {
                            crate::sdk::config::BuiltinTools::resolve_model_tool_candidates(
                                &call.name,
                            )
                            .iter()
                            .copied()
                            .find(|&cand| is_registered_tool(cand))
                        })
                {
                    alias_target.clone_into(&mut call.name);
                    call.was_repaired = true;
                } else if let Some(inferred) =
                    infer_unique_tool_from_args(active_specs, &call.arguments)
                {
                    inferred.as_str().clone_into(&mut call.name);
                    call.was_repaired = true;
                }
            }
        }
        if self.calls.len() > 1 && self.calls.iter().any(|c| is_valid_name(&c.name)) {
            self.calls.retain(|c| is_valid_name(&c.name));
        }
        if self.calls.is_empty() && !self.malformed.is_empty() {
            let mut next_idx = start_index;
            let mut remaining = Vec::with_capacity(self.malformed.len());
            for m in self.malformed.drain(..) {
                if m.reason == MalformedToolCallReason::MissingName
                    && !m.raw_excerpt.trim_start().starts_with(JSON_OBJECT_START)
                    && let Some((inferred, val)) =
                        recover_missing_name_call_from_excerpt(&m.raw_excerpt, active_specs)
                {
                    let arguments_raw = val.to_string();
                    self.calls.push(ParsedToolCall {
                        id: allocate_id(next_idx),
                        index: next_idx,
                        name: inferred.as_str().to_owned(),
                        arguments_raw,
                        arguments: val,
                        was_repaired: true,
                    });
                    next_idx = next_idx.saturating_add(1);
                    continue;
                }
                remaining.push(m);
            }
            self.malformed = remaining;
        }
    }
}

fn recover_missing_name_call_from_excerpt(
    raw_excerpt: &str,
    active_specs: &[crate::tool::ToolSpec],
) -> Option<(crate::types::ToolName, serde_json::Value)> {
    // (a) Structured XML (`<arg_key>...</arg_key><arg_value>...</arg_value>` or
    //     `<parameter=...>...</parameter>`) or JSON object tail with corrupted prefix.
    let extracted_args = extract_arguments_str(raw_excerpt);
    let candidate_str = if extracted_args.trim_start().starts_with(JSON_OBJECT_START) {
        extracted_args
    } else if let Some(brace_pos) = raw_excerpt.find(JSON_OBJECT_START)
        && let Some(json_tail) = raw_excerpt.get(brace_pos..)
    {
        super::json_repair::extract_object_substring(json_tail)
    } else {
        String::new()
    };

    if !candidate_str.is_empty() {
        let parsed_val =
            serde_json::from_str::<serde_json::Value>(&candidate_str).or_else(|raw_err| {
                tracing::trace!(error = %raw_err, "Retrying repaired JSON for inferred tool call");
                serde_json::from_str::<serde_json::Value>(&repair_json(&candidate_str))
            });
        match parsed_val {
            Ok(raw_val) if raw_val.is_object() => {
                let val = raw_val
                    .get(KEY_ARGUMENTS)
                    .or_else(|| raw_val.get(KEY_PARAMETERS))
                    .filter(|v| v.is_object())
                    .cloned()
                    .unwrap_or(raw_val);
                if let Some(inferred) = infer_unique_tool_from_args(active_specs, &val) {
                    let normalized =
                        normalize_recovered_args_for_tool(active_specs, inferred.as_str(), &val);
                    return Some((inferred, normalized));
                }
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(error = %err, "Failed to parse candidate tool call arguments");
            }
        }
    }

    if let Some(xml_str_map) = parse_nameless_xml_args_string_map(raw_excerpt) {
        let xml_val = serde_json::Value::Object(xml_str_map);
        if let Some(inferred) = infer_unique_tool_from_args(active_specs, &xml_val) {
            let normalized =
                normalize_recovered_args_for_tool(active_specs, inferred.as_str(), &xml_val);
            return Some((inferred, normalized));
        }
    }

    // (b) Orphaned closing `</arg_value>` or `</parameter>` WITHOUT `<arg_key>` / `<parameter=`.
    let has_xml_key = raw_excerpt.contains(TAG_ARG_KEY_START)
        || raw_excerpt.contains(TAG_ARG_KEY_END)
        || raw_excerpt.contains(TAG_PARAMETER_EQ_PREFIX);
    if !has_xml_key
        && let Some(close_pos) = raw_excerpt
            .find(TAG_ARG_VALUE_END)
            .or_else(|| raw_excerpt.find(TAG_PARAMETER_END))
        && let Some(before_close) = raw_excerpt.get(..close_pos)
    {
        let trimmed_before = before_close.trim();
        let inner = trimmed_before
            .strip_prefix(TAG_ARG_VALUE_START)
            .or_else(|| trimmed_before.strip_prefix(TAG_PARAMETER_SIMPLE_START))
            .unwrap_or(trimmed_before)
            .trim();
        if !inner.is_empty() {
            let mut cmd_map = serde_json::Map::with_capacity(1);
            cmd_map.insert(
                KEY_COMMAND.to_owned(),
                serde_json::Value::String(inner.to_owned()),
            );
            let cmd_obj = serde_json::Value::Object(cmd_map);
            if let Some(inferred) = infer_unique_tool_from_args(active_specs, &cmd_obj) {
                return Some((inferred, cmd_obj));
            }
        }
    }

    None
}

fn normalize_recovered_args_for_tool(
    active_specs: &[crate::tool::ToolSpec],
    tool_name: &str,
    val: &serde_json::Value,
) -> serde_json::Value {
    match active_specs
        .iter()
        .find(|spec| spec.name.as_str() == tool_name)
    {
        Some(spec) => spec.normalize_arg_aliases(val),
        None => val.clone(),
    }
}

/// Infers a unique [`crate::types::ToolName`] when `args` matches exactly one spec in `specs`.
///
/// Requires all keys in `args` to be declared in `spec.parameters["properties"]` and pass validation.
#[must_use]
pub fn infer_unique_tool_from_args(
    specs: &[crate::tool::ToolSpec],
    args: &serde_json::Value,
) -> Option<crate::types::ToolName> {
    let obj = args.as_object()?;
    if obj.is_empty() {
        return None;
    }
    let mut required_matched: Vec<&crate::types::ToolName> = Vec::new();
    let mut optional_matched: Vec<&crate::types::ToolName> = Vec::new();
    for spec in specs {
        let Some(props) = spec
            .parameters
            .get("properties")
            .and_then(serde_json::Value::as_object)
        else {
            continue;
        };
        if !obj.keys().all(|k| props.contains_key(k)) {
            continue;
        }
        if spec.validate_args(args).is_ok() {
            let has_required = spec
                .parameters
                .get(KEY_REQUIRED)
                .and_then(serde_json::Value::as_array)
                .is_some_and(|arr| !arr.is_empty());
            if has_required {
                required_matched.push(&spec.name);
            } else {
                optional_matched.push(&spec.name);
            }
        }
    }
    if required_matched.len() == 1 {
        return required_matched.first().copied().cloned();
    }
    if required_matched.is_empty() && optional_matched.len() == 1 {
        return optional_matched.first().copied().cloned();
    }
    None
}

/// Allocates the [`ToolCallId`] for the tool call at a given 0-based turn index.
pub type ToolCallIdAllocator<'a> = &'a dyn Fn(usize) -> ToolCallId;

fn positional_tool_call_id(index: usize) -> ToolCallId {
    ToolCallId::new(format!("{POSITIONAL_TOOL_CALL_ID_PREFIX}{index}"))
}

fn bounded_excerpt(raw: &str) -> &str {
    if raw.len() <= MALFORMED_TOOL_CALL_EXCERPT_MAX_BYTES {
        return raw;
    }
    let mut end = MALFORMED_TOOL_CALL_EXCERPT_MAX_BYTES;
    while !raw.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    raw.get(..end).unwrap_or("")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchToolOpener {
    StandardToolCall,
    BailingToolCode,
    MiniCpmFunction,
    Gemma4ToolCall,
    DeepSeekToolCall,
    GigaChat4GcmlInvoke,
    Inkling2InvokeJson,
    MinistralToolCalls,
}

impl BatchToolOpener {
    const ALL: &[Self] = &[
        Self::StandardToolCall,
        Self::BailingToolCode,
        Self::MiniCpmFunction,
        Self::Gemma4ToolCall,
        Self::DeepSeekToolCall,
        Self::GigaChat4GcmlInvoke,
        Self::Inkling2InvokeJson,
        Self::MinistralToolCalls,
    ];

    const fn tags(self) -> (&'static str, Option<&'static str>) {
        match self {
            Self::StandardToolCall => (TAG_TOOL_CALL_START, Some(TAG_TOOL_CALL_END)),
            Self::BailingToolCode => (TAG_TOOL_CODE_START, Some(TAG_TOOL_ASSISTANTSP_START)),
            Self::MiniCpmFunction => (TAG_MINICPM_FUNC_START, Some(TAG_MINICPM_FUNC_END)),
            Self::Gemma4ToolCall => (TAG_GEMMA4_TOOL_CALL_START, Some(TAG_GEMMA4_TOOL_CALL_END)),
            Self::DeepSeekToolCall => (
                TAG_DEEPSEEK_TOOL_CALL_BEGIN,
                Some(TAG_DEEPSEEK_TOOL_CALL_END),
            ),
            Self::GigaChat4GcmlInvoke => (TAG_GCML_INVOKE_OPEN_PREFIX, Some(TAG_GCML_INVOKE_CLOSE)),
            Self::Inkling2InvokeJson => (
                flm_tokenizer::chat_template::dialects::inkling2::INKLING2_CONTENT_INVOKE_TOOL_JSON,
                Some(flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE),
            ),
            Self::MinistralToolCalls => (TAG_MINISTRAL_TOOL_CALLS, None),
        }
    }
}

/// Parses all tool calls from a complete text string, classifying unparseable blocks as
/// [`MalformedToolCall`]s and assigning IDs through `allocate_id` (`L164.B.1`, `L164.B.4`).
#[must_use]
pub fn parse_tool_calls_outcome(
    text: &str,
    start_index: usize,
    allocate_id: ToolCallIdAllocator<'_>,
) -> ToolCallParse {
    let stripped = strip_think_tags(text);
    if let Some(harmony_pos) = crate::parser::harmony::earliest_harmony_opener_pos(&stripped) {
        let earliest_batch_pos = BatchToolOpener::ALL
            .iter()
            .filter_map(|&op| stripped.find(op.tags().0))
            .min();
        if earliest_batch_pos.is_none_or(|bp| harmony_pos < bp) {
            return crate::parser::harmony::parse_harmony_outcome(
                &stripped,
                &crate::parser::dialects::FunctionNameMap::new(),
                start_index,
                allocate_id,
            );
        }
    }
    let mut outcome = ToolCallParse::default();
    let mut cursor = 0;
    let mut index = start_index;

    while let Some(rest) = stripped.get(cursor..)
        && !rest.is_empty()
    {
        let next_match = BatchToolOpener::ALL
            .iter()
            .filter_map(|&op| rest.find(op.tags().0).map(|pos| (pos, op)))
            .min_by_key(|&(pos, _)| pos);
        let Some((start_rel, opener)) = next_match else {
            break;
        };
        let (start_tag, end_tag_opt) = opener.tags();
        let start_pos = cursor.saturating_add(start_rel);
        if let Some(prefix) = stripped.get(cursor..start_pos) {
            outcome.clean_text.push_str(prefix);
        }
        let after_start = start_pos.saturating_add(start_tag.len());
        let tail = stripped.get(after_start..).unwrap_or(EMPTY_STR);

        if let Some(end_tag) = end_tag_opt {
            let (raw_content, is_closed, next_cursor) = match tail.find(end_tag) {
                Some(end_rel) => (
                    tail.get(..end_rel).unwrap_or(EMPTY_STR),
                    true,
                    after_start
                        .saturating_add(end_rel)
                        .saturating_add(end_tag.len()),
                ),
                None => (tail, false, stripped.len()),
            };
            index = match opener {
                BatchToolOpener::StandardToolCall
                | BatchToolOpener::BailingToolCode
                | BatchToolOpener::MiniCpmFunction => {
                    parse_one_or_batch_tool_calls(raw_content, index, allocate_id, &mut outcome)
                }
                BatchToolOpener::Gemma4ToolCall => parse_gemma4_outcome_block(
                    raw_content,
                    is_closed,
                    index,
                    allocate_id,
                    &mut outcome,
                ),
                BatchToolOpener::DeepSeekToolCall => parse_deepseek_outcome_block(
                    raw_content,
                    is_closed,
                    index,
                    allocate_id,
                    &mut outcome,
                ),
                BatchToolOpener::GigaChat4GcmlInvoke => parse_gcml_outcome_block(
                    raw_content,
                    is_closed,
                    index,
                    allocate_id,
                    &mut outcome,
                ),
                BatchToolOpener::Inkling2InvokeJson => parse_inkling2_outcome_block(
                    raw_content,
                    is_closed,
                    index,
                    allocate_id,
                    &mut outcome,
                ),
                BatchToolOpener::MinistralToolCalls => index,
            };
            cursor = next_cursor;
        } else if let Some(arr_end) = find_balanced_json_array_end(tail) {
            let array_slice = tail.get(..arr_end).unwrap_or(EMPTY_STR);
            index = parse_ministral_outcome_block(array_slice, index, allocate_id, &mut outcome);
            cursor = after_start.saturating_add(arr_end);
        } else {
            record_named_or_missing_malformed(
                extract_ministral_candidate_name(tail),
                tail,
                &mut outcome,
            );
            cursor = stripped.len();
        }
    }

    if let Some(tail) = stripped.get(cursor..) {
        outcome.clean_text.push_str(tail);
    }
    strip_deepseek_wrapper_markers(&mut outcome.clean_text);
    promote_standalone_json_tool_call(index, allocate_id, &mut outcome);
    outcome
}

fn promote_standalone_json_tool_call(
    index: usize,
    allocate_id: ToolCallIdAllocator<'_>,
    outcome: &mut ToolCallParse,
) {
    if !outcome.calls.is_empty() || !outcome.malformed.is_empty() {
        return;
    }
    let unfenced = strip_fences(outcome.clean_text.trim()).trim().to_owned();
    if unfenced.starts_with(JSON_OBJECT_START)
        && unfenced.ends_with(JSON_OBJECT_END)
        && let Ok(serde_json::Value::Object(map)) =
            serde_json::from_str::<serde_json::Value>(&unfenced)
        && (map.get(KEY_NAME).is_some_and(serde_json::Value::is_string)
            || map
                .get(KEY_TOOL_NAME)
                .is_some_and(serde_json::Value::is_string))
        && map
            .get(KEY_ARGUMENTS)
            .is_some_and(serde_json::Value::is_object)
    {
        let next_index = push_single_tool_call(&unfenced, index, allocate_id, outcome);
        tracing::debug!(
            next_index,
            calls = outcome.calls.len(),
            "promoted raw json tool call into parsed call"
        );
        if !outcome.calls.is_empty() {
            outcome.clean_text.clear();
        }
    }
}

fn strip_deepseek_wrapper_markers(clean_text: &mut String) {
    for marker in [
        TAG_DEEPSEEK_TOOL_CALLS_BEGIN,
        TAG_DEEPSEEK_TOOL_CALLS_END,
        TAG_GCML_TOOL_CALLS_OPEN,
        TAG_GCML_TOOL_CALLS_CLOSE,
    ] {
        if clean_text.contains(marker) {
            *clean_text = clean_text.replace(marker, EMPTY_STR);
        }
    }
    let stripped_inkling = crate::parser::strip_inkling2_frames_to_visible_text(clean_text);
    if stripped_inkling != *clean_text {
        *clean_text = stripped_inkling;
    }
}

fn parse_inkling2_outcome_block(
    raw_content: &str,
    is_closed: bool,
    index: usize,
    allocate_id: ToolCallIdAllocator<'_>,
    outcome: &mut ToolCallParse,
) -> usize {
    let header_marker = flm_tokenizer::chat_template::dialects::inkling2::INKLING2_MESSAGE_MODEL;
    let header_fn_name = outcome.clean_text.rfind(header_marker).and_then(|pos| {
        let tail = outcome
            .clean_text
            .get(pos.saturating_add(header_marker.len())..)
            .unwrap_or("")
            .trim()
            .to_owned();
        if tail.contains("<|") {
            return None;
        }
        outcome.clean_text.truncate(pos);
        (!tail.is_empty()).then_some(tail)
    });
    if !is_closed {
        record_named_or_missing_malformed(header_fn_name, raw_content, outcome);
        return index;
    }
    match crate::parser::parse_inkling2_tool_call_outcome(raw_content, header_fn_name.as_deref()) {
        crate::parser::Inkling2ToolParseOutcome::Parsed {
            name,
            arguments,
            arguments_json,
            was_repaired,
        } => {
            outcome.calls.push(ParsedToolCall {
                id: allocate_id(index),
                index,
                name,
                arguments_raw: arguments_json,
                arguments,
                was_repaired,
            });
            index.saturating_add(1)
        }
        crate::parser::Inkling2ToolParseOutcome::Malformed { name, reason } => {
            outcome
                .malformed
                .push(MalformedToolCall::new(name, reason, raw_content));
            index
        }
    }
}

fn parse_gcml_outcome_block(
    raw_content: &str,
    is_closed: bool,
    index: usize,
    allocate_id: ToolCallIdAllocator<'_>,
    outcome: &mut ToolCallParse,
) -> usize {
    if !is_closed {
        record_named_or_missing_malformed(
            extract_gcml_candidate_name(raw_content),
            raw_content,
            outcome,
        );
        return index;
    }
    match parse_gcml_invoke_outcome(raw_content) {
        GcmlInvokeParseOutcome::Parsed {
            name,
            arguments,
            arguments_json,
            was_repaired,
        } => {
            outcome.calls.push(ParsedToolCall {
                id: allocate_id(index),
                index,
                name,
                arguments_raw: arguments_json,
                arguments,
                was_repaired,
            });
            index.saturating_add(1)
        }
        GcmlInvokeParseOutcome::Malformed { name, reason } => {
            outcome
                .malformed
                .push(MalformedToolCall::new(name, reason, raw_content));
            index
        }
    }
}

fn record_named_or_missing_malformed(
    name: Option<String>,
    raw_excerpt: &str,
    outcome: &mut ToolCallParse,
) {
    let reason = if name.is_some() {
        MalformedToolCallReason::UnparseableArguments
    } else {
        MalformedToolCallReason::MissingName
    };
    outcome
        .malformed
        .push(MalformedToolCall::new(name, reason, raw_excerpt));
}

fn push_delta_to_outcome(
    delta: crate::parser::ToolCallDelta,
    index: usize,
    was_repaired: bool,
    raw_excerpt: &str,
    allocate_id: ToolCallIdAllocator<'_>,
    outcome: &mut ToolCallParse,
) -> usize {
    let Some(name) = delta.name.filter(|n| is_valid_or_namespaced_tool_name(n)) else {
        outcome.malformed.push(MalformedToolCall::new(
            None,
            MalformedToolCallReason::MissingName,
            raw_excerpt,
        ));
        return index;
    };
    match delta.parsed_arguments {
        Some(arguments) if arguments.is_object() => {
            outcome.calls.push(ParsedToolCall {
                id: allocate_id(index),
                index,
                name,
                arguments_raw: delta.arguments_buffer,
                arguments,
                was_repaired,
            });
            index.saturating_add(1)
        }
        Some(_) => {
            outcome.malformed.push(MalformedToolCall::new(
                Some(name),
                MalformedToolCallReason::ArgumentsNotObject,
                raw_excerpt,
            ));
            index
        }
        None => {
            outcome.malformed.push(MalformedToolCall::new(
                Some(name),
                MalformedToolCallReason::UnparseableArguments,
                raw_excerpt,
            ));
            index
        }
    }
}

fn extract_gemma4_candidate_name(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let after_call = trimmed
        .strip_prefix(GEMMA4_CALL_PREFIX)
        .unwrap_or(trimmed)
        .trim_start();
    let name_end = after_call
        .find(|c: char| c == JSON_OBJECT_START || c.is_whitespace())
        .unwrap_or(after_call.len());
    let candidate = after_call.get(..name_end)?.trim();
    is_valid_or_namespaced_tool_name(candidate).then(|| candidate.to_owned())
}

fn parse_gemma4_outcome_block(
    raw_content: &str,
    is_closed: bool,
    index: usize,
    allocate_id: ToolCallIdAllocator<'_>,
    outcome: &mut ToolCallParse,
) -> usize {
    if is_closed
        && raw_content.trim().ends_with(JSON_OBJECT_END)
        && let Some(delta) = parse_gemma4_tool_call_body(raw_content, index)
    {
        return push_delta_to_outcome(delta, index, false, raw_content, allocate_id, outcome);
    }
    record_named_or_missing_malformed(
        extract_gemma4_candidate_name(raw_content),
        raw_content,
        outcome,
    );
    index
}

fn split_deepseek_name_and_args(raw: &str) -> Option<(&str, &str)> {
    let trimmed = raw.trim();
    let without_func = trimmed
        .strip_prefix(DEEPSEEK_FUNC_PREFIX)
        .and_then(|s| s.strip_prefix(TAG_DEEPSEEK_TOOL_SEP))
        .unwrap_or(trimmed);
    let (name, args_part) = if let Some(sep_pos) = without_func.find(TAG_DEEPSEEK_TOOL_SEP) {
        let n = without_func.get(..sep_pos)?.trim();
        let a = without_func
            .get(sep_pos.saturating_add(TAG_DEEPSEEK_TOOL_SEP.len())..)?
            .trim();
        (n, a)
    } else {
        let first = without_func.lines().next()?.trim();
        let rest = without_func.get(first.len()..).unwrap_or(EMPTY_STR).trim();
        (first, rest)
    };
    is_valid_or_namespaced_tool_name(name).then_some((name, args_part))
}

fn clean_deepseek_fenced_args(args_part: &str) -> &str {
    let stripped_open = args_part
        .strip_prefix(FENCE_JSON_START)
        .or_else(|| args_part.strip_prefix(FENCE_TRIPLE_BACKTICK))
        .unwrap_or(args_part)
        .trim();
    stripped_open
        .strip_suffix(FENCE_TRIPLE_BACKTICK)
        .unwrap_or(stripped_open)
        .trim()
}

fn parse_deepseek_outcome_block(
    raw_content: &str,
    is_closed: bool,
    index: usize,
    allocate_id: ToolCallIdAllocator<'_>,
    outcome: &mut ToolCallParse,
) -> usize {
    let candidate = split_deepseek_name_and_args(raw_content);
    let candidate_name = candidate.map(|(n, _)| n.to_owned());
    if !is_closed {
        record_named_or_missing_malformed(candidate_name, raw_content, outcome);
        return index;
    }
    let Some((_, args_part)) = candidate else {
        record_named_or_missing_malformed(None, raw_content, outcome);
        return index;
    };
    let cleaned_args = clean_deepseek_fenced_args(args_part);
    if cleaned_args.is_empty() {
        record_named_or_missing_malformed(candidate_name, raw_content, outcome);
        return index;
    }
    let was_repaired = match serde_json::from_str::<serde_json::Value>(cleaned_args) {
        Ok(_) => false,
        Err(raw_err) => {
            tracing::debug!(error = %raw_err, "DeepSeek tool call JSON requires repair");
            match serde_json::from_str::<serde_json::Value>(&repair_json(cleaned_args)) {
                Ok(_) => true,
                Err(repair_err) => {
                    tracing::debug!(error = %repair_err, "DeepSeek repaired JSON unparseable");
                    record_named_or_missing_malformed(candidate_name, raw_content, outcome);
                    return index;
                }
            }
        }
    };
    if let Some(delta) = parse_deepseek3_tool_call_body(raw_content, index) {
        return push_delta_to_outcome(
            delta,
            index,
            was_repaired,
            raw_content,
            allocate_id,
            outcome,
        );
    }
    record_named_or_missing_malformed(candidate_name, raw_content, outcome);
    index
}

fn extract_ministral_candidate_name(raw: &str) -> Option<String> {
    let key_pos = raw.find(JSON_QUOTED_KEY_NAME)?;
    let after_key = raw.get(key_pos.saturating_add(JSON_QUOTED_KEY_NAME.len())..)?;
    let after_colon = after_key.trim_start().strip_prefix(JSON_COLON_CHAR)?;
    let quoted = after_colon.trim_start().strip_prefix(JSON_QUOTE_CHAR)?;
    let end_quote = quoted.find(JSON_QUOTE_CHAR)?;
    let candidate = quoted.get(..end_quote)?.trim();
    is_valid_or_namespaced_tool_name(candidate).then(|| candidate.to_owned())
}

fn parse_ministral_outcome_block(
    array_slice: &str,
    start_index: usize,
    allocate_id: ToolCallIdAllocator<'_>,
    outcome: &mut ToolCallParse,
) -> usize {
    let trimmed = array_slice.trim();
    let (arr_val, was_repaired) = match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(val) => (val, false),
        Err(raw_err) => {
            tracing::debug!(error = %raw_err, "Ministral tool call array requires JSON repair");
            match serde_json::from_str::<serde_json::Value>(&repair_json(trimmed)) {
                Ok(repaired_val) => (repaired_val, true),
                Err(repair_err) => {
                    tracing::debug!(error = %repair_err, "Ministral repaired array unparseable");
                    record_named_or_missing_malformed(
                        extract_ministral_candidate_name(array_slice),
                        array_slice,
                        outcome,
                    );
                    return start_index;
                }
            }
        }
    };
    let serde_json::Value::Array(items) = arr_val else {
        record_named_or_missing_malformed(None, array_slice, outcome);
        return start_index;
    };
    if items.is_empty() {
        record_named_or_missing_malformed(None, array_slice, outcome);
        return start_index;
    }
    for item in &items {
        if item
            .get(KEY_NAME)
            .and_then(serde_json::Value::as_str)
            .is_none()
        {
            outcome.malformed.push(MalformedToolCall::new(
                None,
                MalformedToolCallReason::MissingName,
                &item.to_string(),
            ));
        }
    }
    let mut idx = start_index;
    for delta in parse_ministral_tool_calls_body(array_slice, start_index) {
        idx = push_delta_to_outcome(delta, idx, was_repaired, array_slice, allocate_id, outcome);
    }
    idx
}

mod single_call;
pub use single_call::*;
