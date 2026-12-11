//! Incremental streaming tool parser and JSON repair engine.
//!
//! Provides the [`StreamingToolParser`] state machine for parsing token chunks,
//! detecting `<tool_call>` and `<think>` blocks using the 5-state whitespace-eating and
//! trailing-holdback FSM (`L106.A.1`), family-specific dialect parsing (`L106.B.1`),
//! streaming partial argument deltas, and repairing truncated or malformed JSON payloads.

use serde::{Deserialize, Serialize};

use crate::types::ToolCallId;

pub mod batch;
pub mod corpora;
pub mod dialects;
pub mod gcml;
pub mod harmony;
pub mod inkling2;
pub(crate) mod json_repair;
pub mod parser_tail;
pub mod template_analyzer;

pub use batch::{
    MALFORMED_TOOL_CALL_EXCERPT_MAX_BYTES, MalformedToolCall, MalformedToolCallReason,
    POSITIONAL_TOOL_CALL_ID_PREFIX, ToolCallIdAllocator, ToolCallParse,
    infer_unique_tool_from_args, parse_tool_calls, parse_tool_calls_outcome,
    parse_tool_calls_with_offset,
};
pub use corpora::{
    CorpusEntry, ExpectedToolCall, all_corpora, corpus_for_dialect, standard_corpora,
    verify_all_corpora, verify_dialect_corpus,
};
pub use dialects::{
    CLOSING_THINK_TAGS, FunctionNameMap, OPENING_THINK_TAGS, ParserDialect,
    TAG_DEEPSEEK_THOUGHT_END, TAG_DEEPSEEK_THOUGHT_START, TAG_DEEPSEEK_TOOL_CALL_BEGIN,
    TAG_DEEPSEEK_TOOL_CALL_END, TAG_DEEPSEEK_TOOL_CALLS_BEGIN, TAG_DEEPSEEK_TOOL_CALLS_END,
    TAG_DEEPSEEK_TOOL_SEP, TAG_GEMMA4_CHANNEL_THOUGHT_END, TAG_GEMMA4_CHANNEL_THOUGHT_START,
    TAG_GEMMA4_CHANNEL_THOUGHT_START_NL, TAG_GEMMA4_THOUGHT_END, TAG_GEMMA4_THOUGHT_START,
    TAG_GEMMA4_THOUGHT_START_NL, TAG_GEMMA4_TOOL_CALL_END, TAG_GEMMA4_TOOL_CALL_START,
    TAG_MINISTRAL_THINK_END, TAG_MINISTRAL_THINK_START, TAG_MINISTRAL_TOOL_CALLS,
    TAG_TOOL_ASSISTANTSP_START, TAG_TOOL_CODE_END, TAG_TOOL_CODE_START, TAG_TOOL_START,
    ThinkingFsmState, ToolSpec, closing_tag_prefix_overlap_len, coalesce_stream_events,
    format_streaming_json_entries, is_ambiguous_tool_name_prefix, parse_deepseek3_tool_call_body,
    parse_gemma4_tool_call_body, parse_ministral_tool_calls_body, parse_qwen3_coder_args_streaming,
    parse_qwen3_coder_args_with_schema, tag_prefix_overlap_len, trailing_whitespace_len,
};
pub use gcml::{
    GcmlInvokeParseOutcome, TAG_GCML_INVOKE_CLOSE, TAG_GCML_INVOKE_OPEN_PREFIX,
    TAG_GCML_PARAM_CLOSE, TAG_GCML_PARAM_OPEN_PREFIX, TAG_GCML_TOOL_CALLS_CLOSE,
    TAG_GCML_TOOL_CALLS_OPEN, extract_gcml_candidate_name, parse_gcml_invoke_body,
    parse_gcml_invoke_outcome,
};
pub use harmony::{
    HARMONY_CALL, HARMONY_RECIPIENT_PREFIX_ALT, HARMONY_RECIPIENT_PREFIX_TO, HarmonyParser,
    HarmonyState, HarmonyStreamTracker, contains_harmony_markers, parse_harmony_complete,
    parse_harmony_outcome,
};
pub use inkling2::{
    Inkling2Channel, Inkling2State, Inkling2StreamTracker, Inkling2ToolParseOutcome,
    parse_inkling2_complete, parse_inkling2_tool_call_body, parse_inkling2_tool_call_outcome,
    strip_inkling2_frames_to_visible_text,
};
pub use json_repair::{parse_qwen_xml_args_to_json_str, repair_json};
pub use parser_tail::find_balanced_array_end;
pub use template_analyzer::{
    StreamingSpecParser, TemplateDiffAnalyzer, ToolCallParserSpec, parse_tool_calls_with_spec,
    parse_with_spec,
};

/// Opening tag for tool call invocation.
pub const TAG_TOOL_CALL_START: &str = "<tool_call>";
/// Closing tag for tool call invocation.
pub const TAG_TOOL_CALL_END: &str = "</tool_call>";
/// Opening tag for thinking channel.
pub const TAG_THINK_START: &str = "<think>";
/// Closing tag for thinking channel.
pub const TAG_THINK_END: &str = "</think>";
/// Opening tag for tool response observation.
pub const TAG_TOOL_RESPONSE_START: &str = "<tool_response>";
/// Closing tag for tool response observation.
pub const TAG_TOOL_RESPONSE_END: &str = "</tool_response>";
/// Opening tag for XML argument key.
pub const TAG_ARG_KEY_START: &str = "<arg_key>";
/// Closing tag for XML argument key.
pub const TAG_ARG_KEY_END: &str = "</arg_key>";
/// Opening tag for XML argument value.
pub const TAG_ARG_VALUE_START: &str = "<arg_value>";
/// Closing tag for XML argument value.
pub const TAG_ARG_VALUE_END: &str = "</arg_value>";
/// Opening tag for `MiniCPM` XML function invocation (`<function name=`).
pub const TAG_MINICPM_FUNC_START: &str = "<function name=";
/// Closing tag for `MiniCPM` XML function invocation (`</function>`).
pub const TAG_MINICPM_FUNC_END: &str = "</function>";
/// Opening tag for `MiniCPM` XML argument parameter (`<param name=`).
pub const TAG_MINICPM_PARAM_START: &str = "<param name=";
/// Closing tag for `MiniCPM` XML argument parameter (`</param>`).
pub const TAG_MINICPM_PARAM_END: &str = "</param>";
/// XML CDATA opening marker (`<![CDATA[`).
pub const CDATA_OPEN: &str = "<![CDATA[";
/// XML CDATA closing marker (`]]>`).
pub const CDATA_CLOSE: &str = "]]>";

const JSON_KEY_NAME: &str = "name";
const JSON_KEY_TOOL_NAME: &str = "tool_name";
const JSON_KEY_FUNCTION: &str = "function";
const JSON_KEY_ARGUMENTS: &str = "arguments";
const JSON_KEY_NAME_QUOTED: &str = "\"name\"";
const JSON_KEY_TOOL_NAME_QUOTED: &str = "\"tool_name\"";
const JSON_KEY_ARGUMENTS_QUOTED: &str = "\"arguments\"";
const JSON_KEY_PARAMETERS_QUOTED: &str = "\"parameters\"";

/// Delta emitted during incremental streaming tool parsing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallDelta {
    /// Unique identifier for this tool call within the turn.
    pub id: ToolCallId,
    /// 0-based index of the tool call in the stream.
    pub index: usize,
    /// Tool name, emitted as soon as discovered in the stream.
    pub name: Option<String>,
    /// Incremental chunk of the arguments string.
    pub arguments_delta: String,
    /// Accumulated raw arguments string so far.
    pub arguments_buffer: String,
    /// Whether this tool call has closed (`</tool_call>`) or finished.
    pub is_complete: bool,
    /// Parsed JSON arguments if complete or successfully repaired.
    pub parsed_arguments: Option<serde_json::Value>,
}

/// Event emitted by the streaming parser for each input chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamEvent {
    /// Plain text content chunk outside of tool calls or thinking.
    Content(String),
    /// Reasoning content chunk within `<think>...</think>`.
    Reasoning(String),
    /// Incremental tool call delta.
    ToolCall(ToolCallDelta),
}

/// A fully parsed and completed tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    /// Unique tool call ID.
    pub id: ToolCallId,
    /// 0-based index of the tool call in the turn.
    pub index: usize,
    /// Name of the tool.
    pub name: String,
    /// Raw arguments string as emitted.
    pub arguments_raw: String,
    /// Parsed arguments JSON.
    pub arguments: serde_json::Value,
    /// Whether this tool call required JSON repair to parse.
    pub was_repaired: bool,
}

/// Internal state of the streaming parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Text,
    Thinking,
    ToolCall,
}

/// JSON string scanning state for streaming argument brace matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonStringScanState {
    Outside,
    InString,
    InStringEscaped,
}

/// Incremental streaming tool parser for agent generation streams.
#[derive(Debug, Clone)]
pub struct StreamingToolParser {
    state: ParserState,
    thinking_fsm: ThinkingFsmState,
    dialect: ParserDialect,
    implicit_thinking: bool,
    pending_prefix: String,
    thinking_hold_buf: String,
    tool_call_buffer: String,
    active_tool_end_tag: &'static str,
    current_call_index: usize,
    current_call_id: Option<ToolCallId>,
    emitted_name: Option<String>,
    emitted_args_offset: usize,
    args_started: bool,
    json_args_start: Option<usize>,
    json_args_scan_pos: usize,
    json_args_depth: i32,
    json_args_string_state: JsonStringScanState,
    json_args_end: Option<usize>,
    ministral_scan_cursor: usize,
    ministral_depth: usize,
    ministral_in_string: bool,
    ministral_escape: bool,
    ministral_started: bool,
    tools: Vec<ToolSpec>,
    registered_tool_names: Vec<String>,
    fn_name_map: FunctionNameMap,
    harmony_tracker: HarmonyStreamTracker,
    inkling2_tracker: Inkling2StreamTracker,
    utf8_tail: Vec<u8>,
    parser_spec: Option<ToolCallParserSpec>,
    spec_parser: Option<StreamingSpecParser>,
}

impl Default for StreamingToolParser {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingToolParser {
    /// Returns `true` when `candidate` is a valid [`crate::types::ToolName`], a namespaced tool
    /// identifier, or an explicitly registered tool name on this parser (`L178.A.1`).
    #[must_use]
    pub fn is_valid_streamed_tool_name(&self, candidate: &str) -> bool {
        crate::types::is_valid_tool_name(candidate)
            || json_repair::is_valid_or_namespaced_tool_name(candidate)
            || self.registered_tool_names.iter().any(|n| n == candidate)
    }
}

pub use dialects::strip_think_tags;
pub(crate) use json_repair::repair_discarded_content;
use json_repair::{
    extract_arguments_str, extract_name_from_raw, find_field_value_offset,
    parse_or_repair_arguments,
};
