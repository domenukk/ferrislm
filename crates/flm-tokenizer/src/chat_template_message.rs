//! Strongly-typed chat messages and multimodal content parts for [`crate::ChatTemplate`].

use serde::{Deserialize, Serialize};

use crate::{
    chat_template_markers::ChatRole, chat_template_md_tmpl::ToolCallSpec,
    chat_template_tool_spec::format_tool_call, plan::MediaRef,
};

/// Strongly-typed individual content part in a chat message (`docs/design/multimodal_tokenizer.md` §4.4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContentPart {
    /// Plain text content run.
    Text(String),
    /// Image media attachment reference.
    Image(MediaRef),
    /// Video media attachment reference.
    Video(MediaRef),
    /// Audio media attachment reference.
    Audio(MediaRef),
}

impl ContentPart {
    /// Create a plain text content part.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }
    /// Create an image content part from a media reference.
    #[must_use]
    pub const fn image(media: MediaRef) -> Self {
        Self::Image(media)
    }
    /// Create a video content part from a media reference.
    #[must_use]
    pub const fn video(media: MediaRef) -> Self {
        Self::Video(media)
    }
    /// Create an audio content part from a media reference.
    #[must_use]
    pub const fn audio(media: MediaRef) -> Self {
        Self::Audio(media)
    }
    /// Return the text slice if this is a text part.
    #[must_use]
    pub const fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            Self::Image(_) | Self::Video(_) | Self::Audio(_) => None,
        }
    }
    /// Return the media reference if this is an image, video, or audio part.
    #[must_use]
    pub const fn media_ref(&self) -> Option<MediaRef> {
        match self {
            Self::Image(m) | Self::Video(m) | Self::Audio(m) => Some(*m),
            Self::Text(_) => None,
        }
    }
}

impl From<String> for ContentPart {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}
impl From<&str> for ContentPart {
    fn from(s: &str) -> Self {
        Self::Text(s.to_owned())
    }
}
impl From<MediaRef> for ContentPart {
    fn from(m: MediaRef) -> Self {
        Self::Image(m)
    }
}
impl PartialEq<str> for ContentPart {
    fn eq(&self, other: &str) -> bool {
        matches!(self, Self::Text(s) if s.as_str() == other)
    }
}
impl PartialEq<&str> for ContentPart {
    fn eq(&self, other: &&str) -> bool {
        matches!(self, Self::Text(s) if s.as_str() == *other)
    }
}
impl PartialEq<String> for ContentPart {
    fn eq(&self, other: &String) -> bool {
        matches!(self, Self::Text(s) if s == other)
    }
}

/// Helper conversion trait allowing flexible construction of [`ChatMessage`] content from
/// string slices, `String`, single [`ContentPart`], or `Vec<ContentPart>`.
pub trait IntoMessageContent {
    /// Convert `self` into an owned vector of [`ContentPart`] items.
    fn into_content(self) -> Vec<ContentPart>;
}
impl IntoMessageContent for Vec<ContentPart> {
    fn into_content(self) -> Vec<ContentPart> {
        self
    }
}
impl IntoMessageContent for ContentPart {
    fn into_content(self) -> Vec<ContentPart> {
        vec![self]
    }
}
impl IntoMessageContent for String {
    fn into_content(self) -> Vec<ContentPart> {
        vec![ContentPart::Text(self)]
    }
}
impl IntoMessageContent for &str {
    fn into_content(self) -> Vec<ContentPart> {
        vec![ContentPart::Text(self.to_owned())]
    }
}
impl<const N: usize> IntoMessageContent for [ContentPart; N] {
    fn into_content(self) -> Vec<ContentPart> {
        self.to_vec()
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WireMessageContent {
    Single(String),
    Parts(Vec<ContentPart>),
}

fn deserialize_message_content<'de, D>(deserializer: D) -> Result<Vec<ContentPart>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match WireMessageContent::deserialize(deserializer)? {
        WireMessageContent::Single(s) => Ok(vec![ContentPart::Text(s)]),
        WireMessageContent::Parts(parts) => Ok(parts),
    }
}

/// A structured chat message (`docs/design/multimodal_tokenizer.md` §4.4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Strongly-typed role.
    pub role: ChatRole,
    /// Message content parts (ordered sequence of text and media attachments).
    #[serde(deserialize_with = "deserialize_message_content")]
    pub content: Vec<ContentPart>,
    /// Optional explicit reasoning content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Optional structured tool calls (`L143.A.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallSpec>>,
    /// Identifier of the tool call this `Tool` message answers (`L165.D.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    /// Construct a new chat message from role and content.
    #[must_use]
    pub fn new(role: ChatRole, content: impl IntoMessageContent) -> Self {
        Self {
            role,
            content: content.into_content(),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// Attach structured tool calls to this message (`L143.A.1`).
    #[must_use]
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCallSpec>) -> Self {
        self.tool_calls = Some(tool_calls);
        self
    }

    /// Attach the identifier of the tool call this message answers (`L165.D.3`).
    #[must_use]
    pub fn with_tool_call_id(mut self, tool_call_id: impl Into<String>) -> Self {
        self.tool_call_id = Some(tool_call_id.into());
        self
    }

    /// Construct a new system message.
    #[must_use]
    pub fn system(content: impl IntoMessageContent) -> Self {
        Self::new(ChatRole::System, content)
    }

    /// Construct a new user message.
    #[must_use]
    pub fn user(content: impl IntoMessageContent) -> Self {
        Self::new(ChatRole::User, content)
    }

    /// Construct a new assistant message.
    #[must_use]
    pub fn assistant(content: impl IntoMessageContent) -> Self {
        Self::new(ChatRole::Assistant, content)
    }

    /// Construct a new assistant message invoking a tool call.
    #[must_use]
    pub fn assistant_tool_call(name: &str, arguments: &serde_json::Value) -> Self {
        let mut msg = Self::new(ChatRole::Assistant, format_tool_call(name, arguments));
        msg.tool_calls = Some(vec![ToolCallSpec::new(name, arguments.clone())]);
        msg
    }

    /// Construct a new assistant message with thinking reasoning.
    #[must_use]
    pub fn assistant_with_thinking(
        content: impl IntoMessageContent,
        reasoning: impl Into<String>,
    ) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into_content(),
            reasoning_content: Some(reasoning.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// Construct a new thinking role message.
    #[must_use]
    pub fn thinking(content: impl IntoMessageContent) -> Self {
        Self::new(ChatRole::Thinking, content)
    }

    /// Construct a new tool message.
    #[must_use]
    pub fn tool(content: impl IntoMessageContent) -> Self {
        Self::new(ChatRole::Tool, content)
    }

    /// Construct a new tool observation message.
    #[must_use]
    pub fn observation(content: impl IntoMessageContent) -> Self {
        Self::new(ChatRole::Tool, content)
    }

    /// Return the concatenated text of all text parts.
    #[must_use]
    pub fn text(&self) -> String {
        let mut out = String::new();
        for part in &self.content {
            if let ContentPart::Text(t) = part {
                out.push_str(t);
            }
        }
        out
    }

    /// Borrow the message text when it consists of at most one text part, avoiding allocation.
    #[must_use]
    pub fn text_cow(&self) -> std::borrow::Cow<'_, str> {
        match self.content.as_slice() {
            [] => std::borrow::Cow::Borrowed(""),
            [ContentPart::Text(s)] => std::borrow::Cow::Borrowed(s.as_str()),
            _ => std::borrow::Cow::Owned(self.text()),
        }
    }

    /// Return `true` if this message contains any media parts (image, video, audio).
    #[must_use]
    pub fn has_media(&self) -> bool {
        self.content
            .iter()
            .any(|part| !matches!(part, ContentPart::Text(_)))
    }
}
