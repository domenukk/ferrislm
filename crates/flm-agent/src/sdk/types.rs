//! Domain types, multimodal content, streaming handles, and error types for `flm_agent::sdk`.
//!
//! Provides `Content`, `Image`, `Audio`, `Video`, `Document`, `ChatResponseHandle`,
//! `StreamChunk`, `ResponseEvent`, and `Error` for the embedded agent SDK and `agy-bridge` drop-in layer.

use std::{
    fmt,
    ops::Deref,
    path::Path,
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::message::{ContentPart, Message, MessageMeta, Role};

/// Error type returned by the embedded agent SDK (`agy-bridge` `Error` drop-in compatibility).
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Error {
    /// Invalid agent, model, or tool configuration.
    #[error("invalid configuration: {message}")]
    InvalidConfig {
        /// Details of the configuration error.
        message: String,
    },
    /// Model generation or backend transport failure.
    #[error("backend error: {message}")]
    BackendError {
        /// Details of the backend failure.
        message: String,
    },
    /// Tool registration or execution failure.
    #[error("tool error: {message}")]
    ToolError {
        /// Details of the tool error.
        message: String,
    },
    /// Operation attempted on an agent that has been shut down or not started.
    #[error("agent is not started or has already been shut down")]
    AgentNotStarted,
    /// Turn was cancelled by the caller or hit a timeout/budget ceiling.
    #[error("turn cancelled: {reason}")]
    Cancelled {
        /// Reason for cancellation.
        reason: String,
    },
    /// I/O error reading/writing files or sockets.
    #[error("I/O error: {message}")]
    Io {
        /// Details of the I/O error.
        message: String,
    },
}

impl From<crate::registry::RegistryError> for Error {
    fn from(err: crate::registry::RegistryError) -> Self {
        Self::ToolError {
            message: err.to_string(),
        }
    }
}

impl From<crate::tool::ToolError> for Error {
    fn from(err: crate::tool::ToolError) -> Self {
        Self::ToolError {
            message: err.to_string(),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            message: err.to_string(),
        }
    }
}

impl From<serde_json::Error> for Error {
    fn from(err: serde_json::Error) -> Self {
        Self::InvalidConfig {
            message: err.to_string(),
        }
    }
}

const DEFAULT_IMAGE_EXTENSION: &str = "png";
const MIME_IMAGE_PNG: &str = "image/png";
const MIME_IMAGE_JPEG: &str = "image/jpeg";
const MIME_IMAGE_WEBP: &str = "image/webp";
const MIME_IMAGE_GIF: &str = "image/gif";
const MIME_IMAGE_SVG: &str = "image/svg+xml";
const MIME_IMAGE_BMP: &str = "image/bmp";

const MEDIA_LABEL_IMAGE: &str = "Image";
const MEDIA_LABEL_AUDIO: &str = "Audio";
const MEDIA_LABEL_VIDEO: &str = "Video";
const MEDIA_LABEL_DOCUMENT: &str = "Document";

fn empty_arc_bytes() -> Arc<[u8]> {
    Arc::from(&[][..])
}

fn arc_bytes_is_empty(bytes: &Arc<[u8]>) -> bool {
    bytes.is_empty()
}

const LENIENT_BASE64_ENGINE: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    base64::engine::GeneralPurposeConfig::new()
        .with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
);

/// Encodes `bytes` as RFC 4648 standard Base64 with `=` padding.
#[must_use]
pub(crate) fn encode_standard_base64(bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Decodes RFC 4648 standard Base64 (accepting both padded and unpadded inputs).
pub(crate) fn decode_standard_base64(input: &str) -> Result<Vec<u8>, String> {
    use base64::Engine as _;
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    LENIENT_BASE64_ENGINE
        .decode(trimmed)
        .map_err(|err| format!("invalid base64 payload: {err}"))
}

mod serde_base64_arc_bytes {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S>(data: &Arc<[u8]>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&super::encode_standard_base64(data))
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<Arc<[u8]>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let encoded = String::deserialize(deserializer)?;
        let decoded = super::decode_standard_base64(&encoded).map_err(serde::de::Error::custom)?;
        let media_ref = flm_tokenizer::MediaRef::from_bytes(&decoded);
        Ok(media_ref
            .payload_bytes()
            .unwrap_or_else(|| Arc::<[u8]>::from(decoded)))
    }
}

fn format_media_marker(label: &str, mime_type: &str, byte_len: usize, sha256_hex: &str) -> String {
    format!("[{label}: {mime_type}, {byte_len} bytes, sha256={sha256_hex}]")
}

fn format_document_marker(
    name_str: &str,
    mime_str: &str,
    byte_len: usize,
    sha256_hex: &str,
) -> String {
    let clean_name = name_str.replace([']', '\n', '\r'], "_");
    if !clean_name.is_empty() && clean_name != mime_str {
        format!(
            "[{MEDIA_LABEL_DOCUMENT}: {mime_str}, name={clean_name}, {byte_len} bytes, sha256={sha256_hex}]"
        )
    } else {
        format!("[{MEDIA_LABEL_DOCUMENT}: {mime_str}, {byte_len} bytes, sha256={sha256_hex}]")
    }
}

fn build_registered_media_payload(
    label: &str,
    bytes: &[u8],
    mime_type: &str,
) -> (Arc<[u8]>, String) {
    let media_ref = flm_tokenizer::MediaRef::from_bytes(bytes);
    let data = media_ref
        .payload_bytes()
        .unwrap_or_else(|| Arc::<[u8]>::from(bytes));
    let marker = format_media_marker(label, mime_type, bytes.len(), &media_ref.to_hex());
    (data, marker)
}

/// Image payload for multimodal agent input (`agy-bridge` `Image` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Image {
    /// MIME type (e.g. `"image/png"`, `"image/jpeg"`).
    pub mime_type: String,
    /// Retained raw image payload bytes.
    #[serde(with = "serde_base64_arc_bytes", default = "empty_arc_bytes")]
    pub data: Arc<[u8]>,
    /// Content-addressed prompt marker (`[Image: <mime>, <len> bytes, sha256=<64-hex>]`).
    pub data_description: String,
}

impl Image {
    /// Creates an `Image` from raw bytes and MIME type, registering the payload in [`flm_tokenizer::MediaRef`].
    #[must_use]
    pub fn from_bytes(bytes: &[u8], mime_type: impl Into<String>) -> Self {
        let mime = mime_type.into();
        let (data, data_description) =
            build_registered_media_payload(MEDIA_LABEL_IMAGE, bytes, &mime);
        Self {
            mime_type: mime,
            data,
            data_description,
        }
    }

    /// Creates an `Image` by decoding a standard Base64 string (`STANDARD` or `STANDARD_NO_PAD`).
    ///
    /// Logs a warning and initializes an empty byte payload instead of panicking if `b64` is malformed.
    #[must_use]
    pub fn from_base64(b64: impl Into<String>, mime_type: impl Into<String>) -> Self {
        let b64_str = b64.into();
        let mime = mime_type.into();
        match decode_standard_base64(&b64_str) {
            Ok(decoded) => Self::from_bytes(&decoded, mime),
            Err(err) => {
                tracing::warn!(
                    mime_type = %mime,
                    base64_len = b64_str.len(),
                    error = %err,
                    "malformed base64 passed to Image::from_base64; using empty byte payload"
                );
                Self::from_bytes(&[], mime)
            }
        }
    }

    /// Returns a slice of the raw image bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    /// Encodes the raw image bytes as RFC 4648 standard Base64.
    #[must_use]
    pub fn to_base64(&self) -> String {
        encode_standard_base64(&self.data)
    }

    /// Reads an `Image` from a file path on disk.
    ///
    /// # Errors
    /// Returns [`Error::Io`] if the file cannot be read.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, Error> {
        let p = path.as_ref();
        let bytes = std::fs::read(p)?;
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or(DEFAULT_IMAGE_EXTENSION)
            .to_ascii_lowercase();
        let mime = match ext.as_str() {
            "jpg" | "jpeg" => MIME_IMAGE_JPEG,
            "webp" => MIME_IMAGE_WEBP,
            "gif" => MIME_IMAGE_GIF,
            "svg" => MIME_IMAGE_SVG,
            "bmp" => MIME_IMAGE_BMP,
            _ => MIME_IMAGE_PNG,
        };
        Ok(Self::from_bytes(&bytes, mime))
    }
}

/// Document payload for multimodal agent input (`agy-bridge` `Document` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Document {
    /// Document title or filename.
    pub name: String,
    /// Document text content or content-addressed binary marker.
    pub text: String,
    /// Optional MIME type for binary documents (e.g. `"application/pdf"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    /// Optional raw binary document bytes (e.g. PDF payload).
    #[serde(
        with = "serde_base64_arc_bytes",
        default = "empty_arc_bytes",
        skip_serializing_if = "arc_bytes_is_empty"
    )]
    pub data: Arc<[u8]>,
}

impl Document {
    /// Creates a `Document` from a title/filename and UTF-8 text content.
    #[must_use]
    pub fn from_text(name: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            text: text.into(),
            mime_type: None,
            data: empty_arc_bytes(),
        }
    }

    /// Creates a binary `Document` (such as a PDF) from raw bytes, registering the payload in [`flm_tokenizer::MediaRef`].
    #[must_use]
    pub fn from_bytes(name: impl Into<String>, mime_type: impl Into<String>, bytes: &[u8]) -> Self {
        let name_str = name.into();
        let mime_str = mime_type.into();
        let media_ref = flm_tokenizer::MediaRef::from_bytes(bytes);
        let data = media_ref
            .payload_bytes()
            .unwrap_or_else(|| Arc::<[u8]>::from(bytes));
        let marker = format_document_marker(&name_str, &mime_str, bytes.len(), &media_ref.to_hex());
        Self {
            name: name_str,
            text: marker,
            mime_type: Some(mime_str),
            data,
        }
    }

    /// Returns the raw binary document bytes (empty for plain-text documents).
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    /// Encodes the raw binary document bytes as RFC 4648 standard Base64.
    #[must_use]
    pub fn to_base64(&self) -> String {
        encode_standard_base64(&self.data)
    }
}

/// Audio payload for multimodal agent input (`agy-bridge` `Audio` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Audio {
    /// MIME type (e.g. `"audio/wav"`).
    pub mime_type: String,
    /// Retained raw audio payload bytes.
    #[serde(with = "serde_base64_arc_bytes", default = "empty_arc_bytes")]
    pub data: Arc<[u8]>,
    /// Content-addressed prompt marker (`[Audio: <mime>, <len> bytes, sha256=<64-hex>]`).
    pub data_description: String,
}

impl Audio {
    /// Creates an `Audio` payload from raw bytes and MIME type, registering the payload in [`flm_tokenizer::MediaRef`].
    #[must_use]
    pub fn from_bytes(bytes: &[u8], mime_type: impl Into<String>) -> Self {
        let mime = mime_type.into();
        let (data, data_description) =
            build_registered_media_payload(MEDIA_LABEL_AUDIO, bytes, &mime);
        Self {
            mime_type: mime,
            data,
            data_description,
        }
    }

    /// Creates an `Audio` payload by decoding a standard Base64 string (`STANDARD` or `STANDARD_NO_PAD`).
    #[must_use]
    pub fn from_base64(b64: impl Into<String>, mime_type: impl Into<String>) -> Self {
        let b64_str = b64.into();
        let mime = mime_type.into();
        match decode_standard_base64(&b64_str) {
            Ok(decoded) => Self::from_bytes(&decoded, mime),
            Err(err) => {
                tracing::warn!(
                    mime_type = %mime,
                    base64_len = b64_str.len(),
                    error = %err,
                    "malformed base64 passed to Audio::from_base64; using empty byte payload"
                );
                Self::from_bytes(&[], mime)
            }
        }
    }

    /// Returns a slice of the raw audio bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    /// Encodes the raw audio bytes as RFC 4648 standard Base64.
    #[must_use]
    pub fn to_base64(&self) -> String {
        encode_standard_base64(&self.data)
    }
}

/// Video payload for multimodal agent input (`agy-bridge` `Video` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Video {
    /// MIME type (e.g. `"video/mp4"`).
    pub mime_type: String,
    /// Retained raw video payload bytes.
    #[serde(with = "serde_base64_arc_bytes", default = "empty_arc_bytes")]
    pub data: Arc<[u8]>,
    /// Content-addressed prompt marker (`[Video: <mime>, <len> bytes, sha256=<64-hex>]`).
    pub data_description: String,
}

impl Video {
    /// Creates a `Video` payload from raw bytes and MIME type, registering the payload in [`flm_tokenizer::MediaRef`].
    #[must_use]
    pub fn from_bytes(bytes: &[u8], mime_type: impl Into<String>) -> Self {
        let mime = mime_type.into();
        let (data, data_description) =
            build_registered_media_payload(MEDIA_LABEL_VIDEO, bytes, &mime);
        Self {
            mime_type: mime,
            data,
            data_description,
        }
    }

    /// Creates a `Video` payload by decoding a standard Base64 string (`STANDARD` or `STANDARD_NO_PAD`).
    #[must_use]
    pub fn from_base64(b64: impl Into<String>, mime_type: impl Into<String>) -> Self {
        let b64_str = b64.into();
        let mime = mime_type.into();
        match decode_standard_base64(&b64_str) {
            Ok(decoded) => Self::from_bytes(&decoded, mime),
            Err(err) => {
                tracing::warn!(
                    mime_type = %mime,
                    base64_len = b64_str.len(),
                    error = %err,
                    "malformed base64 passed to Video::from_base64; using empty byte payload"
                );
                Self::from_bytes(&[], mime)
            }
        }
    }

    /// Returns a slice of the raw video bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    /// Encodes the raw video bytes as RFC 4648 standard Base64.
    #[must_use]
    pub fn to_base64(&self) -> String {
        encode_standard_base64(&self.data)
    }
}

/// Single multimodal primitive (`Text`, `Image`, `Document`, `Audio`, `Video`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContentPrimitive {
    /// Plain text part.
    Text(String),
    /// Image part.
    Image(Image),
    /// Document part.
    Document(Document),
    /// Audio part.
    Audio(Audio),
    /// Video part.
    Video(Video),
}

impl From<&str> for ContentPrimitive {
    fn from(s: &str) -> Self {
        Self::Text(s.to_owned())
    }
}

impl From<String> for ContentPrimitive {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

impl From<Image> for ContentPrimitive {
    fn from(img: Image) -> Self {
        Self::Image(img)
    }
}

impl From<Document> for ContentPrimitive {
    fn from(doc: Document) -> Self {
        Self::Document(doc)
    }
}

impl From<Audio> for ContentPrimitive {
    fn from(audio: Audio) -> Self {
        Self::Audio(audio)
    }
}

impl From<Video> for ContentPrimitive {
    fn from(video: Video) -> Self {
        Self::Video(video)
    }
}

/// Multimodal input content accepted by [`super::AgentHandle::chat`] and [`super::AgentHandle::chat_text`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Content {
    /// Single plain-text prompt.
    Text(String),
    /// Multi-part content sequence.
    Parts(Vec<ContentPrimitive>),
}

fn append_registered_media_description(
    out: &mut String,
    label: &str,
    mime_type: &str,
    bytes: &[u8],
    existing_description: &str,
) {
    let media_ref = flm_tokenizer::MediaRef::from_bytes(bytes);
    let sha_hex = media_ref.to_hex();
    if existing_description.contains(&sha_hex) {
        out.push_str(existing_description);
    } else {
        out.push_str(&format_media_marker(
            label,
            mime_type,
            bytes.len(),
            &sha_hex,
        ));
        if !existing_description.is_empty() {
            out.push(' ');
            out.push_str(existing_description);
        }
    }
}

impl Content {
    /// Renders this `Content` into a prompt string for `AgentLoop`.
    #[must_use]
    pub fn to_prompt_text(&self) -> String {
        match self {
            Self::Text(t) => t.clone(),
            Self::Parts(parts) => {
                let mut out = String::new();
                for part in parts {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    match part {
                        ContentPrimitive::Text(t) => out.push_str(t),
                        ContentPrimitive::Image(img) => {
                            append_registered_media_description(
                                &mut out,
                                MEDIA_LABEL_IMAGE,
                                &img.mime_type,
                                &img.data,
                                &img.data_description,
                            );
                        }
                        ContentPrimitive::Document(doc) => {
                            if let Some(ref mime) = doc.mime_type {
                                let media_ref = flm_tokenizer::MediaRef::from_bytes(&doc.data);
                                let sha_hex = media_ref.to_hex();
                                if doc.text.contains(&sha_hex) {
                                    out.push_str(&doc.text);
                                } else {
                                    out.push_str(&format_document_marker(
                                        &doc.name,
                                        mime,
                                        doc.data.len(),
                                        &sha_hex,
                                    ));
                                }
                            } else {
                                out.push_str("<document name=\"");
                                out.push_str(&doc.name);
                                out.push_str("\">\n");
                                out.push_str(&doc.text);
                                out.push_str("\n</document>");
                            }
                        }
                        ContentPrimitive::Audio(aud) => {
                            append_registered_media_description(
                                &mut out,
                                MEDIA_LABEL_AUDIO,
                                &aud.mime_type,
                                &aud.data,
                                &aud.data_description,
                            );
                        }
                        ContentPrimitive::Video(vid) => {
                            append_registered_media_description(
                                &mut out,
                                MEDIA_LABEL_VIDEO,
                                &vid.mime_type,
                                &vid.data,
                                &vid.data_description,
                            );
                        }
                    }
                }
                out
            }
        }
    }
}

impl From<&str> for Content {
    fn from(s: &str) -> Self {
        Self::Text(s.to_owned())
    }
}

impl From<String> for Content {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

impl From<&String> for Content {
    fn from(s: &String) -> Self {
        Self::Text(s.clone())
    }
}

impl From<Image> for Content {
    fn from(img: Image) -> Self {
        Self::Parts(vec![ContentPrimitive::Image(img)])
    }
}

impl From<Document> for Content {
    fn from(doc: Document) -> Self {
        Self::Parts(vec![ContentPrimitive::Document(doc)])
    }
}

impl From<Audio> for Content {
    fn from(audio: Audio) -> Self {
        Self::Parts(vec![ContentPrimitive::Audio(audio)])
    }
}

impl From<Video> for Content {
    fn from(video: Video) -> Self {
        Self::Parts(vec![ContentPrimitive::Video(video)])
    }
}

impl From<Vec<ContentPrimitive>> for Content {
    fn from(parts: Vec<ContentPrimitive>) -> Self {
        Self::Parts(parts)
    }
}

/// Role of a conversation message (`agy-bridge` `MessageRole` compatibility).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    /// System instruction message.
    System,
    /// User message.
    User,
    /// Assistant / model message.
    #[serde(alias = "model")]
    Assistant,
    /// Tool observation message.
    Tool,
}

impl MessageRole {
    /// Alias for [`Self::Assistant`] matching Gemini `model` role.
    pub const MODEL: Self = Self::Assistant;

    /// Converts from [`crate::message::Role`].
    #[must_use]
    pub const fn from_flm_role(role: Role) -> Self {
        match role {
            Role::System => Self::System,
            Role::User => Self::User,
            Role::Assistant => Self::Assistant,
            Role::Tool => Self::Tool,
        }
    }

    /// Converts into [`crate::message::Role`].
    #[must_use]
    pub const fn to_flm_role(self) -> Role {
        match self {
            Self::System => Role::System,
            Self::User => Role::User,
            Self::Assistant => Role::Assistant,
            Self::Tool => Role::Tool,
        }
    }
}

/// Conversation message in an agent's history (`agy-bridge` `ConversationMessage` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationMessage {
    /// Message role (`User`, `Assistant`, `System`, `Tool`).
    pub role: MessageRole,
    /// Textual content of the message.
    pub content: String,
    /// Optional chain-of-thought reasoning trace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought: Option<String>,
    /// Structured content parts (`ToolCall`, `ToolResult`, `Reasoning`, `Text`) for lossless multi-turn persistence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<ContentPart>,
    /// Optional provider-specific signed or redacted reasoning metadata preserved across multi-step turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_reasoning_meta: Option<Box<crate::types::ProviderReasoningMeta>>,
}

impl ConversationMessage {
    /// Creates a new user `ConversationMessage`.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::User,
            content: content.into(),
            thought: None,
            parts: Vec::new(),
            provider_reasoning_meta: None,
        }
    }

    /// Creates a new assistant `ConversationMessage`.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: content.into(),
            thought: None,
            parts: Vec::new(),
            provider_reasoning_meta: None,
        }
    }

    /// Converts a [`crate::message::Message`] into a `ConversationMessage`.
    #[must_use]
    pub fn from_flm_message(msg: &Message) -> Self {
        let mut text = String::new();
        let mut thought = String::new();
        for part in &msg.content {
            match part {
                ContentPart::Text(t) => {
                    if !text.is_empty() && !t.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(t);
                }
                ContentPart::Reasoning(r) => {
                    if !thought.is_empty() && !r.is_empty() {
                        thought.push('\n');
                    }
                    thought.push_str(r);
                }
                ContentPart::ToolCall {
                    name, arguments, ..
                } => {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str("[tool_call: ");
                    text.push_str(name);
                    text.push('(');
                    text.push_str(arguments);
                    text.push_str(")]");
                }
                ContentPart::ToolResult { output, .. } => {
                    if !text.is_empty() && !output.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(output);
                }
            }
        }
        Self {
            role: MessageRole::from_flm_role(msg.role),
            content: text,
            thought: (!thought.is_empty()).then_some(thought),
            parts: msg.content.clone(),
            provider_reasoning_meta: msg.meta.provider_reasoning_meta.clone(),
        }
    }

    /// Converts this `ConversationMessage` into a [`crate::message::Message`].
    #[must_use]
    pub fn to_flm_message(&self, id: impl Into<String>) -> Message {
        let parts = if self.parts.is_empty() {
            let mut fallback = Vec::new();
            if let Some(ref th) = self.thought
                && !th.is_empty()
            {
                fallback.push(ContentPart::Reasoning(th.clone()));
            }
            fallback.push(ContentPart::Text(self.content.clone()));
            fallback
        } else {
            self.parts.clone()
        };
        Message {
            id: crate::types::MessageId::new(id.into()),
            role: self.role.to_flm_role(),
            content: parts,
            meta: MessageMeta {
                provider_reasoning_meta: self.provider_reasoning_meta.clone(),
                ..MessageMeta::default()
            },
        }
    }
}

/// Token modality category (`agy-bridge` compatibility).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    /// Text tokens.
    Text,
    /// Image tokens.
    Image,
    /// Audio tokens.
    Audio,
    /// Video tokens.
    Video,
}

/// Per-modality token count (`agy-bridge` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModalityTokenCount {
    /// Modality kind.
    pub modality: Modality,
    /// Number of tokens.
    pub token_count: u32,
}

/// Token usage metadata for a turn or session (`agy-bridge` `UsageMetadata` compatibility).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageMetadata {
    /// Prompt / input token count.
    pub prompt_token_count: u32,
    /// Completion / output token count.
    pub candidates_token_count: u32,
    /// Reasoning / thought token count.
    pub thoughts_token_count: u32,
    /// Total tokens consumed (`prompt + candidates + thoughts`).
    pub total_token_count: u32,
}

/// Reason an agent turn stopped (`agy-bridge` `StopReason` compatibility).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// Completed normally.
    #[default]
    Completed,
    /// Reached maximum step or token budget.
    MaxSteps,
    /// Cancelled by the caller.
    Cancelled,
    /// Aborted due to loop detection or repeated malformed tool calls.
    Error,
}

/// Workflow script execution progress (`agy-bridge` `WorkflowProgress` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowProgress {
    /// Optional script path.
    pub script_path: Option<String>,
    /// Optional inline script source.
    pub script: Option<String>,
    /// Optional workflow description.
    pub description: Option<String>,
    /// Output emitted by the workflow.
    pub output: String,
}

/// A single reasoning/tool execution step in an agent turn (`agy-bridge` `Step` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    /// Zero-based step index within the turn.
    pub index: u32,
    /// Visible assistant response text produced in this step.
    pub text: String,
    /// Chain-of-thought reasoning produced in this step.
    pub thought: String,
    /// Names of tools invoked during this step.
    pub tool_calls: Vec<String>,
    /// Subagent nesting depth (`0` for root agent).
    pub depth: u32,
    /// Optional workflow progress payload.
    pub workflow_progress: Option<WorkflowProgress>,
}

/// Wrapper around the final response text returned by [`ChatResponseHandle::text`].
///
/// Implements `Deref<Target = str>`, `Display`, `AsRef<str>`, and `.into_string()` so callers
/// can both call `text.trim()` directly AND `text.into_string()` (`agy-bridge` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatResult(pub String);

impl ChatResult {
    /// Consumes this `ChatResult` and returns the inner `String`.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }

    /// Returns the response text as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for ChatResult {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for ChatResult {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ChatResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<ChatResult> for String {
    fn from(res: ChatResult) -> Self {
        res.0
    }
}

/// Streaming chunk emitted by [`ChatResponseHandle::next_chunk`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamChunk {
    /// Incremental visible text delta.
    Text(String),
    /// Incremental chain-of-thought reasoning delta.
    Thought(String),
    /// Tool call started by the agent.
    ToolCall {
        /// Tool call identifier.
        id: String,
        /// Tool name.
        name: String,
        /// JSON arguments string.
        arguments: String,
    },
    /// Tool execution finished.
    ToolResult {
        /// Tool call identifier.
        id: String,
        /// Tool name.
        name: String,
        /// Tool output string.
        output: String,
        /// Whether the tool returned an error.
        is_error: bool,
    },
    /// Completed step summary.
    Step(Step),
}

/// Alias for [`StreamChunk`] (`agy-bridge` `ResponseEvent` compatibility).
pub type ResponseEvent = StreamChunk;

/// Shared state populated when a [`ChatResponseHandle`] turn finishes.
#[derive(Debug, Default)]
pub struct ChatResponseSharedState {
    /// Final accumulated response text.
    pub final_text: String,
    /// Structured JSON output (when the response is valid JSON or `response_schema` was set).
    pub structured_output: Option<serde_json::Value>,
    /// Turn token usage metadata.
    pub usage: Option<UsageMetadata>,
    /// Completed steps in this turn.
    pub steps: Vec<Step>,
    /// Terminal error, if the turn failed.
    pub error: Option<Error>,
}

/// Streaming response handle returned by [`super::AgentHandle::chat`].
#[derive(Debug)]
pub struct ChatResponseHandle {
    pub(crate) rx: mpsc::Receiver<Result<StreamChunk, Error>>,
    pub(crate) shared_state: Arc<Mutex<ChatResponseSharedState>>,
}

impl ChatResponseHandle {
    /// Receives the next [`StreamChunk`] from the active turn, or `None` when the turn is complete.
    pub async fn next_chunk(&mut self) -> Option<Result<StreamChunk, Error>> {
        self.rx.recv().await
    }

    /// Alias for [`Self::next_chunk`] (`agy-bridge` compatibility).
    pub async fn next_event(&mut self) -> Option<Result<ResponseEvent, Error>> {
        self.next_chunk().await
    }

    /// Drains the stream to completion and returns the final response text wrapped in [`ChatResult`].
    ///
    /// # Errors
    /// Returns [`Error`] if any stream chunk yields an error.
    pub async fn text(mut self) -> Result<ChatResult, Error> {
        let mut accumulated = String::new();
        while let Some(item) = self.rx.recv().await {
            match item? {
                StreamChunk::Text(delta) => accumulated.push_str(&delta),
                StreamChunk::Thought(_)
                | StreamChunk::ToolCall { .. }
                | StreamChunk::ToolResult { .. }
                | StreamChunk::Step(_) => {}
            }
        }
        let (err_opt, final_text) = {
            let guard = self
                .shared_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (guard.error.clone(), guard.final_text.clone())
        };
        if let Some(err) = err_opt {
            return Err(err);
        }
        if !final_text.is_empty() {
            return Ok(ChatResult(final_text));
        }
        Ok(ChatResult(accumulated))
    }

    /// Drains the stream to completion and returns all executed [`Step`]s.
    ///
    /// # Errors
    /// Returns [`Error`] if the turn fails.
    pub async fn steps(mut self) -> Result<Vec<Step>, Error> {
        let mut collected = Vec::new();
        while let Some(item) = self.rx.recv().await {
            if let StreamChunk::Step(s) = item? {
                collected.push(s);
            }
        }
        let (err_opt, shared_steps) = {
            let guard = self
                .shared_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (guard.error.clone(), guard.steps.clone())
        };
        if let Some(err) = err_opt {
            return Err(err);
        }
        if !shared_steps.is_empty() {
            return Ok(shared_steps);
        }
        Ok(collected)
    }

    /// Returns the token [`UsageMetadata`] once the stream has completed.
    #[must_use]
    pub fn usage(&self) -> Option<UsageMetadata> {
        self.shared_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .usage
            .clone()
    }

    /// Returns the parsed structured JSON output once the stream has completed.
    #[must_use]
    pub fn structured_output(&self) -> Option<serde_json::Value> {
        self.shared_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .structured_output
            .clone()
    }
}
