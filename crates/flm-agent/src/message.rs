//! Message and content representations.

use serde::{Deserialize, Serialize};

use crate::types::{MessageId, TokenCount};

/// Role of the message author.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role {
    /// System prompt.
    System,
    /// User input.
    User,
    /// Assistant response.
    Assistant,
    /// Tool result.
    Tool,
}

impl Role {
    /// Returns the canonical lowercase string representation of this role.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Single part of a message content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContentPart {
    /// Standard text part.
    Text(String),
    /// Output from a reasoning channel.
    Reasoning(String),
    /// Request to call a tool.
    ToolCall {
        /// Type-safe tool call ID.
        id: crate::types::ToolCallId,
        /// Name of the tool.
        name: String,
        /// JSON-encoded arguments for the tool.
        arguments: String,
    },
    /// Result of a tool call.
    ToolResult {
        /// ID corresponding to the `ToolCall`.
        id: crate::types::ToolCallId,
        /// String output of the tool.
        output: String,
        /// Whether the tool execution resulted in an error.
        is_error: bool,
    },
}

/// Metadata attached to messages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MessageMeta {
    /// Associated token count, if known.
    pub token_count: Option<TokenCount>,
    /// Model name that generated this (if role=Assistant).
    pub model: Option<String>,
    /// Timestamp of message creation.
    pub created_at: Option<u64>,
    /// Generation statistics if available.
    pub stats: Option<String>,
    /// Parent message ID, if applicable.
    pub parent: Option<MessageId>,
    /// Jujutsu change ID corresponding to this message state (`L71.C.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jj_change_id: Option<String>,
    /// Jujutsu commit ID corresponding to this message state (`L71.C.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jj_commit_id: Option<String>,
    /// Jujutsu operation ID corresponding to this message state (`L71.C.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jj_op_id: Option<String>,
    /// Content-addressed workspace checkpoint ID captured before the turn's first mutation (`L78.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
    /// Raw verbatim generated assistant text and token count (`L153.A.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_raw: Option<AssistantRaw>,
    /// Provider-specific signed or redacted reasoning metadata (`Anthropic` / `Gemini`) preserved across tool steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_reasoning_meta: Option<Box<crate::types::ProviderReasoningMeta>>,
}

/// Raw verbatim generated assistant text and token count (`Track L153.A.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct AssistantRaw {
    /// Raw verbatim text emitted by the model during generation.
    pub text: String,
    /// Token count of the generated raw text.
    pub token_count: usize,
}

impl AssistantRaw {
    /// Constructs a new [`AssistantRaw`].
    #[must_use]
    pub const fn new(text: String, token_count: usize) -> Self {
        Self { text, token_count }
    }
}

/// A structured message representation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    /// Expected non-empty ID for the message.
    pub id: MessageId,
    /// Role for the message.
    pub role: Role,
    /// Parts of the message content.
    pub content: Vec<ContentPart>,
    /// Metadata object.
    pub meta: MessageMeta,
}

impl Message {
    /// Creates a message with role and text content.
    #[must_use]
    pub fn new(role: Role, text: impl Into<String>) -> Self {
        let now_secs = flm_common::Clock::now_epoch_ms().div_euclid(1000);
        Self {
            id: MessageId::new("msg-inbox-wakeup"),
            role,
            content: vec![ContentPart::Text(text.into())],
            meta: MessageMeta {
                token_count: None,
                model: None,
                created_at: Some(now_secs),
                stats: None,
                parent: None,
                jj_change_id: None,
                jj_commit_id: None,
                jj_op_id: None,
                checkpoint_id: None,
                assistant_raw: None,
                provider_reasoning_meta: None,
            },
        }
    }

    /// Creates a user message containing text.
    #[must_use]
    pub fn user(text: impl Into<String>) -> Self {
        Self::new(Role::User, text)
    }

    /// Returns the Unix epoch timestamp in milliseconds for this message, falling back to `now` if unset.
    #[must_use]
    pub fn timestamp_ms(&self) -> u64 {
        self.meta
            .created_at
            .map_or_else(flm_common::Clock::now_epoch_ms, |secs| {
                secs.saturating_mul(1000)
            })
    }

    /// Returns the concatenated text content of the message.
    #[must_use]
    pub fn content_text(&self) -> String {
        self.extract_bounded_searchable_text(usize::MAX)
    }

    /// Extracts all searchable text (`Text`, `Reasoning`, `ToolCall`, `ToolResult`) into a single
    /// pre-allocated UTF-8 string bounded to `max_bytes`, without cloning large payloads.
    #[must_use]
    pub fn extract_bounded_searchable_text(&self, max_bytes: usize) -> String {
        if max_bytes == 0 || self.content.is_empty() {
            return String::new();
        }
        let mut buf = String::with_capacity(max_bytes.min(4096));
        for part in &self.content {
            if buf.len() >= max_bytes {
                break;
            }
            match part {
                ContentPart::Text(s) | ContentPart::Reasoning(s) => {
                    if !s.is_empty() {
                        push_line_bounded(&mut buf, s, max_bytes);
                    }
                }
                ContentPart::ToolCall {
                    name, arguments, ..
                } => {
                    if !name.is_empty() || !arguments.is_empty() {
                        push_line_bounded(&mut buf, name, max_bytes);
                        if !arguments.is_empty() && buf.len() < max_bytes {
                            push_span_bounded(&mut buf, " ", max_bytes);
                            push_span_bounded(&mut buf, arguments, max_bytes);
                        }
                    }
                }
                ContentPart::ToolResult { output, .. } => {
                    if !output.is_empty() {
                        push_line_bounded(&mut buf, output, max_bytes);
                    }
                }
            }
        }
        buf
    }
}

fn push_line_bounded(buf: &mut String, text: &str, max_bytes: usize) {
    if !buf.is_empty() {
        push_span_bounded(buf, "\n", max_bytes);
    }
    push_span_bounded(buf, text, max_bytes);
}

fn push_span_bounded(buf: &mut String, span: &str, max_bytes: usize) {
    let remaining = max_bytes.saturating_sub(buf.len());
    if remaining == 0 || span.is_empty() {
        return;
    }
    let slice = if span.len() <= remaining {
        span
    } else {
        let end = span.floor_char_boundary(remaining);
        &span[..end]
    };
    buf.push_str(slice);
}
