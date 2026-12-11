//! Anthropic `MessagesRequest` -> `ChatMessage` + `MediaSlot` parser preserving `ToolUse.id` (`L128.A.1`, `P2-3`).

#![forbid(unsafe_code)]

use flm_tokenizer::chat_template::{ChatMessage, ChatRole};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{AnthropicMessageContent, ContentBlockParam, MessagesRequest};
use crate::error::ApiError;

#[derive(Debug, Deserialize)]
struct AnthropicToolResultTextItem {
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicToolResultWire {
    Text(String),
    Blocks(Vec<AnthropicToolResultTextItem>),
    Other(Value),
}

#[derive(Debug, Serialize)]
struct AnthropicPromptToolUseEnvelope<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    name: &'a str,
    arguments: &'a Value,
}

fn format_anthropic_tool_use_with_id(id: &str, name: &str, input: &Value) -> String {
    let trimmed_id = id.trim();
    match serde_json::to_string(&AnthropicPromptToolUseEnvelope {
        id: (!trimmed_id.is_empty()).then_some(trimmed_id),
        name,
        arguments: input,
    }) {
        Ok(json_str) => format!("<tool_call>{json_str}</tool_call>"),
        Err(err) => {
            tracing::warn!(error = %err, "Failed serializing Anthropic ToolUse envelope; using fallback");
            flm_tokenizer::chat_template::format_tool_call(name, input)
        }
    }
}

fn extract_anthropic_tool_result_text(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    if val.is_null() {
        return String::new();
    }
    match serde_json::from_value::<AnthropicToolResultWire>(val.clone()) {
        Ok(AnthropicToolResultWire::Text(s)) => s,
        Ok(AnthropicToolResultWire::Blocks(blocks)) => {
            let mut out = String::new();
            for item in blocks {
                if let Some(t) = item.text
                    && !t.is_empty()
                {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(&t);
                }
            }
            if out.is_empty() { val.to_string() } else { out }
        }
        Ok(AnthropicToolResultWire::Other(other)) => other.to_string(),
        Err(err) => {
            tracing::trace!(error = %err, "fallback stringifying Anthropic tool_result content");
            val.to_string()
        }
    }
}

pub(crate) fn parse_anthropic_messages(
    req: &MessagesRequest,
) -> Result<(Vec<ChatMessage>, Vec<flm_tokenizer::MediaSlot>), ApiError> {
    use base64::prelude::*;

    let mut chat_messages = Vec::new();
    let mut media_slots = Vec::new();

    if let Some(sys) = &req.system {
        let sys_text = sys.clone().into_text();
        if !sys_text.trim().is_empty() {
            chat_messages.push(ChatMessage::system(sys_text));
        }
    }

    for msg in &req.messages {
        let role = if msg.role.eq_ignore_ascii_case("assistant") {
            ChatRole::Assistant
        } else {
            ChatRole::User
        };
        match &msg.content {
            AnthropicMessageContent::Text(s) => {
                chat_messages.push(ChatMessage::new(role, s.as_str()));
            }
            AnthropicMessageContent::Blocks(blocks) => {
                let mut parts: Vec<flm_tokenizer::ContentPart> = Vec::new();
                for block in blocks {
                    match block {
                        ContentBlockParam::Text { text } => {
                            parts.push(flm_tokenizer::ContentPart::Text(text.clone()));
                        }
                        ContentBlockParam::Thinking { thinking, .. } => {
                            parts.push(flm_tokenizer::ContentPart::Text(format!(
                                "<think>{thinking}</think>"
                            )));
                        }
                        ContentBlockParam::ToolUse { id, name, input } => {
                            parts.push(flm_tokenizer::ContentPart::Text(
                                format_anthropic_tool_use_with_id(id, name, input),
                            ));
                        }
                        ContentBlockParam::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                        } => {
                            if !parts.is_empty() {
                                chat_messages
                                    .push(ChatMessage::new(role, std::mem::take(&mut parts)));
                            }
                            let obs = extract_anthropic_tool_result_text(content.as_ref());
                            let trimmed_id = tool_use_id.trim();
                            let formatted_obs =
                                match (!trimmed_id.is_empty(), *is_error == Some(true)) {
                                    (true, true) => {
                                        format!(
                                            "[tool_call_id: {trimmed_id}, is_error: true]\n{obs}"
                                        )
                                    }
                                    (true, false) => format!("[tool_call_id: {trimmed_id}]\n{obs}"),
                                    (false, true) => format!("[is_error: true]\n{obs}"),
                                    (false, false) => obs,
                                };
                            let mut tool_msg = ChatMessage::tool(formatted_obs);
                            if !trimmed_id.is_empty() {
                                tool_msg = tool_msg.with_tool_call_id(trimmed_id.to_owned());
                            }
                            chat_messages.push(tool_msg);
                        }
                        ContentBlockParam::Image { source } => {
                            if source.r#type.eq_ignore_ascii_case("base64") {
                                let raw_b64 = source.data.as_deref().unwrap_or("").trim();
                                let payload_b64 = match raw_b64.find(',') {
                                    Some(idx) if raw_b64.starts_with("data:") => {
                                        raw_b64.get(idx.saturating_add(1)..).unwrap_or("").trim()
                                    }
                                    _ => raw_b64,
                                };
                                if payload_b64.is_empty() {
                                    return Err(ApiError::bad_request(
                                        "Anthropic base64 image source data cannot be empty",
                                    ));
                                }
                                let compact_b64: Vec<u8> = payload_b64
                                    .bytes()
                                    .filter(|b| !b.is_ascii_whitespace())
                                    .collect();
                                let decoded_bytes = match BASE64_STANDARD.decode(&compact_b64) {
                                    Ok(b) => b,
                                    Err(first_err) => {
                                        tracing::trace!(error = %first_err, "Retrying Anthropic image base64 without padding");
                                        BASE64_STANDARD_NO_PAD.decode(&compact_b64).map_err(
                                            |e| {
                                                ApiError::bad_request(format!(
                                                    "Invalid base64 in Anthropic image block: {e}"
                                                ))
                                            },
                                        )?
                                    }
                                };
                                if decoded_bytes.is_empty() {
                                    return Err(ApiError::bad_request(
                                        "Decoded Anthropic base64 image bytes cannot be empty",
                                    ));
                                }
                                let media_ref = flm_tokenizer::MediaRef::from_bytes(&decoded_bytes);
                                parts.push(flm_tokenizer::ContentPart::Image(media_ref));
                                media_slots.push(flm_tokenizer::MediaSlot::new(
                                    media_ref.as_bytes(),
                                    flm_tokenizer::MediaKind::Image,
                                    crate::api::chat::DEFAULT_SERVE_IMAGE_GRID,
                                    flm_tokenizer::MediaSource::Bytes(decoded_bytes),
                                ));
                            } else {
                                let url_str = source
                                    .url
                                    .as_deref()
                                    .or(source.data.as_deref())
                                    .unwrap_or("image");
                                let media_ref = crate::api::prep::parse_media_url(url_str);
                                let source_payload = match media_ref.payload_bytes() {
                                    Some(bytes) if !bytes.is_empty() => {
                                        flm_tokenizer::MediaSource::Bytes(bytes.as_ref().to_vec())
                                    }
                                    _ => flm_tokenizer::MediaSource::StoreRef(media_ref.as_bytes()),
                                };
                                parts.push(flm_tokenizer::ContentPart::Image(media_ref));
                                media_slots.push(flm_tokenizer::MediaSlot::new(
                                    media_ref.as_bytes(),
                                    flm_tokenizer::MediaKind::Image,
                                    crate::api::chat::DEFAULT_SERVE_IMAGE_GRID,
                                    source_payload,
                                ));
                            }
                        }
                    }
                }
                if !parts.is_empty() {
                    chat_messages.push(ChatMessage::new(role, parts));
                }
            }
        }
    }
    Ok((chat_messages, media_slots))
}
