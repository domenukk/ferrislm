//! IBM Granite chat dialect: `<|start_of_role|>ROLE<|end_of_role|>CONTENT<|end_of_text|>\n`.
//!
//! Follows the Granite 4 text and Granite-Docling checkpoint templates. Tool declarations go into
//! the system turn, tool calls are `<tool_call>` JSON, and consecutive tool results share one
//! `user` turn. Granite 3 declares tools in a role of its own and is rejected at resolution.

use std::io;

use flm_common::{Error, Result};
use serde::Serialize;

use crate::chat_template::{ChatMessage, ChatRole, ToolSpec, UnknownChatTemplate, markers};

/// Opens a turn header.
pub const GRANITE_ROLE_START: &str = "<|start_of_role|>";
/// Closes a turn header.
pub const GRANITE_ROLE_END: &str = "<|end_of_role|>";
/// Turn-close and stop marker.
pub const GRANITE_TURN_CLOSE: &str = "<|end_of_text|>";
/// Turn-close marker with the newline every template puts after it.
pub const GRANITE_TURN_CLOSE_NL: &str = "<|end_of_text|>\n";
/// System turn header.
pub const GRANITE_SYSTEM_START: &str = "<|start_of_role|>system<|end_of_role|>";
/// User turn header, also used for tool results.
pub const GRANITE_USER_START: &str = "<|start_of_role|>user<|end_of_role|>";
/// Assistant turn header and generation prompt.
pub const GRANITE_ASSISTANT_START: &str = "<|start_of_role|>assistant<|end_of_role|>";

const TOOLS_PREFIX: &str = "You are a helpful assistant with access to the following tools. You may call one or more tools to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const TOOLS_SUFFIX: &str = "\n</tools>\n\nFor each tool call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>. If a tool does not exist in the provided list of tools, notify the user that you do not have the ability to fulfill the request.";
const SECTION_SEPARATOR: &str = "\n\n";
const TOOL_CALL_NAME_OPEN: &str = "<tool_call>\n{\"name\": \"";
const TOOL_CALL_ARGUMENTS: &str = "\", \"arguments\": ";
const TOOL_CALL_CLOSE: &str = "}\n</tool_call>";
const TOOL_RESPONSE_OPEN: &str = "\n<tool_response>\n";
const TOOL_RESPONSE_CLOSE: &str = "\n</tool_response>";
const TOOL_TYPE_FUNCTION: &str = "function";

/// Granite 3 role that carries tool declarations outside the system turn.
const GRANITE3_TOOLS_ROLE: &str = "<|start_of_role|>available_tools<|end_of_role|>";
const REASON_GRANITE3_TEMPLATE: &str =
    "Granite 3 chat template (separate 'available_tools' role) is not supported";
/// Jinja assignment holding the system message Granite 4.0 uses when a conversation has none.
const JINJA_DEFAULT_SYSTEM_OPEN: &str = "g4_default_system_message = '";
const JINJA_STRING_CLOSE: char = '\'';

const JSON_ITEM_SEPARATOR: &[u8] = b", ";
const JSON_KEY_SEPARATOR: &[u8] = b": ";

/// Writes JSON the way Jinja's `tojson` does, with a space after every `,` and `:`.
struct JinjaJsonFormatter;

impl serde_json::ser::Formatter for JinjaJsonFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(JSON_ITEM_SEPARATOR)
        }
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(JSON_ITEM_SEPARATOR)
        }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(JSON_KEY_SEPARATOR)
    }
}

fn jinja_json<T: Serialize>(value: &T) -> Result<String> {
    let mut bytes = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut bytes, JinjaJsonFormatter);
    value
        .serialize(&mut serializer)
        .map_err(|err| Error::Config(format!("failed to serialize Granite tool JSON: {err}")))?;
    String::from_utf8(bytes)
        .map_err(|err| Error::Config(format!("Granite tool JSON is not UTF-8: {err}")))
}

/// Function declaration as `transformers` passes it to a chat template.
#[derive(Serialize)]
struct FunctionDeclaration<'a> {
    r#type: &'static str,
    function: &'a ToolSpec,
}

/// Returns `true` when a checkpoint template frames turns with Granite role markers.
#[must_use]
pub fn is_granite_template_text(template: &str) -> bool {
    template.contains(GRANITE_ROLE_START) && template.contains(GRANITE_ROLE_END)
}

/// Rejects Granite templates whose tool turns this dialect does not reproduce.
///
/// # Errors
/// Returns [`UnknownChatTemplate`] for Granite 3 templates.
pub fn check_granite_template_supported(
    template: &str,
) -> std::result::Result<(), UnknownChatTemplate> {
    if template.contains(GRANITE3_TOOLS_ROLE) {
        return Err(UnknownChatTemplate::malformed(REASON_GRANITE3_TEMPLATE));
    }
    Ok(())
}

/// Reads the system message a checkpoint template inserts when the conversation has none.
#[must_use]
pub fn default_system_message(template: &str) -> Option<&str> {
    let (_, rest) = template.split_once(JINJA_DEFAULT_SYSTEM_OPEN)?;
    rest.split_once(JINJA_STRING_CLOSE).map(|(text, _)| text)
}

/// Appends the system turn: the leading system message, then tool declarations. Without either,
/// `default_system` is used when the checkpoint has one.
///
/// # Errors
/// Returns an error if a tool declaration cannot be serialized.
pub fn render_granite_header_into(
    first_sys: Option<&ChatMessage>,
    tools: &[ToolSpec],
    default_system: Option<&str>,
    out: &mut String,
) -> Result<()> {
    let system_text = first_sys.map(ChatMessage::text_cow);
    let system = system_text
        .as_deref()
        .map(|raw| markers::sanitize_role_delimiters(ChatRole::System, raw))
        .filter(|text| !text.is_empty());
    if tools.is_empty() {
        let body = system.as_deref().or(default_system);
        if let Some(body) = body {
            out.push_str(GRANITE_SYSTEM_START);
            out.push_str(body);
            out.push_str(GRANITE_TURN_CLOSE_NL);
        }
        return Ok(());
    }
    out.push_str(GRANITE_SYSTEM_START);
    if first_sys.is_some() {
        if let Some(text) = system.as_deref() {
            out.push_str(text);
        }
        out.push_str(SECTION_SEPARATOR);
    }
    out.push_str(TOOLS_PREFIX);
    for tool in tools {
        let json = jinja_json(&FunctionDeclaration {
            r#type: TOOL_TYPE_FUNCTION,
            function: tool,
        })?;
        out.push('\n');
        out.push_str(&markers::sanitize_serialized_tool_spec(&json));
    }
    out.push_str(TOOLS_SUFFIX);
    out.push_str(GRANITE_TURN_CLOSE_NL);
    Ok(())
}

/// Appends the assistant's tool calls after `has_text` content, one `<tool_call>` block per line.
///
/// # Errors
/// Returns an error if call arguments cannot be serialized.
pub fn push_granite_tool_calls(msg: &ChatMessage, has_text: bool, out: &mut String) -> Result<()> {
    for (idx, call) in msg.tool_calls.iter().flatten().enumerate() {
        if has_text || idx > 0 {
            out.push('\n');
        }
        let arguments = match &call.arguments {
            serde_json::Value::String(raw) => raw.clone(),
            structured => jinja_json(structured)?,
        };
        out.push_str(TOOL_CALL_NAME_OPEN);
        out.push_str(&markers::sanitize_serialized_tool_spec(&call.name));
        out.push_str(TOOL_CALL_ARGUMENTS);
        out.push_str(&markers::sanitize_serialized_tool_spec(&arguments));
        out.push_str(TOOL_CALL_CLOSE);
    }
    Ok(())
}

/// Opens a turn for `role`. Tool results open a `user` turn unless one is already open.
pub fn push_granite_turn_open(role: ChatRole, in_tool_run: &mut bool, out: &mut String) {
    let continues_tool_run = role == ChatRole::Tool && *in_tool_run;
    *in_tool_run = role == ChatRole::Tool;
    if !continues_tool_run {
        out.push_str(match role {
            ChatRole::System => GRANITE_SYSTEM_START,
            ChatRole::User | ChatRole::Tool => GRANITE_USER_START,
            ChatRole::Assistant | ChatRole::Thinking => GRANITE_ASSISTANT_START,
        });
    }
    if role == ChatRole::Tool {
        out.push_str(TOOL_RESPONSE_OPEN);
    }
}

/// Closes a turn for `role`, leaving it open when the next message continues a run of tool results.
pub fn push_granite_turn_close(role: ChatRole, next_is_tool: bool, out: &mut String) {
    if role == ChatRole::Tool {
        out.push_str(TOOL_RESPONSE_CLOSE);
        if next_is_tool {
            return;
        }
    }
    out.push_str(GRANITE_TURN_CLOSE_NL);
}

/// Appends one message after the system header. The templates have no reasoning field, so
/// [`ChatRole::Thinking`] messages and `reasoning_content` are left out, as they are upstream.
///
/// # Errors
/// Returns an error if call arguments cannot be serialized.
pub fn render_granite_turn_into(
    msg: &ChatMessage,
    body_text: &str,
    next_msg: Option<&ChatMessage>,
    in_tool_run: &mut bool,
    out: &mut String,
) -> Result<()> {
    if msg.role == ChatRole::Thinking {
        return Ok(());
    }
    push_granite_turn_open(msg.role, in_tool_run, out);
    let clean = markers::sanitize_role_delimiters(msg.role, body_text);
    out.push_str(&clean);
    if msg.role == ChatRole::Assistant {
        push_granite_tool_calls(msg, !clean.is_empty(), out)?;
    }
    let next_is_tool = next_msg.is_some_and(|next| next.role == ChatRole::Tool);
    push_granite_turn_close(msg.role, next_is_tool, out);
    Ok(())
}

/// Renders a whole conversation.
///
/// # Errors
/// Returns an error if a tool declaration or call cannot be serialized.
pub fn render_granite_with_tools_into(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    default_system: Option<&str>,
    add_generation_prompt: bool,
    out: &mut String,
) -> Result<()> {
    let first_sys = messages.first().filter(|m| m.role == ChatRole::System);
    render_granite_header_into(first_sys, tools, default_system, out)?;
    let mut in_tool_run = false;
    for (idx, msg) in messages
        .iter()
        .enumerate()
        .skip(usize::from(first_sys.is_some()))
    {
        let body = msg.text_cow();
        render_granite_turn_into(msg, &body, messages.get(idx + 1), &mut in_tool_run, out)?;
    }
    if add_generation_prompt {
        out.push_str(GRANITE_ASSISTANT_START);
    }
    Ok(())
}
