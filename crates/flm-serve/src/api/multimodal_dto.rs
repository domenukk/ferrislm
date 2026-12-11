//! Strongly-typed multimodal output DTOs shared across `/v1/chat/completions`, SSE streaming,
//! and WebAssembly client targets (`Track L207.D`).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::api::dto::ImageUrlPayload;

const DEFAULT_CHAT_AUDIO_VOICE: &str = "alloy";

fn default_chat_audio_voice() -> String {
    DEFAULT_CHAT_AUDIO_VOICE.to_owned()
}

/// Requested output modality for `POST /v1/chat/completions` (`modalities: ["text", "audio"]` or `["text", "image"]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutputModality {
    /// Text output modality.
    Text,
    /// Audio / speech output modality (`choices[].message.audio` / `delta.audio`).
    Audio,
    /// Image output modality (`choices[].message.images` / `delta.images`).
    Image,
}

/// Audio encoding container format requested via `audio.format` on `POST /v1/chat/completions`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatAudioFormat {
    /// 24 kHz 16-bit mono RIFF/WAVE container (`"wav"`).
    #[default]
    Wav,
    /// Raw little-endian 16-bit mono PCM samples (`"pcm16"`).
    Pcm16,
}

impl ChatAudioFormat {
    /// Canonical lowercase format name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Pcm16 => "pcm16",
        }
    }
}

/// Typed `audio` output configuration block inside [`crate::api::dto::ChatCompletionRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatAudioOutputConfig {
    /// Voice preset identifier (`"alloy"`, `"alba"`, `"onyx"`, etc.).
    #[serde(default = "default_chat_audio_voice")]
    pub voice: String,
    /// Output audio container encoding (`"wav"` or `"pcm16"`).
    #[serde(default)]
    pub format: ChatAudioFormat,
}

impl Default for ChatAudioOutputConfig {
    fn default() -> Self {
        Self {
            voice: default_chat_audio_voice(),
            format: ChatAudioFormat::Wav,
        }
    }
}

/// Completed assistant audio response attached to `choices[].message.audio` (`OpenAI` Audio Chat spec).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatAudioResponse {
    /// Unique identifier for this audio clip (`"audio_<completion_id>"`).
    pub id: String,
    /// Unix timestamp in seconds when this audio object expires.
    pub expires_at: u64,
    /// Base64-encoded audio container bytes (`RIFF/WAVE` or `PCM16`).
    pub data: String,
    /// Text transcript of the synthesized speech.
    pub transcript: String,
}

/// Incremental streaming audio delta attached to `choices[].delta.audio` in SSE chunks.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ChatAudioDelta {
    /// Unique identifier for this audio clip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Unix timestamp in seconds when this audio object expires.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<u64>,
    /// Base64-encoded audio payload chunk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    /// Transcript text chunk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,
}

/// Generated image attachment emitted inside `choices[].message.images` / `delta.images` when
/// `modalities` includes `"image"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatGeneratedImageOutput {
    /// Inline PNG `data:image/png;base64,...` payload.
    pub image_url: ImageUrlPayload,
    /// Optional revised prompt echoed by the image generator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revised_prompt: Option<String>,
}
