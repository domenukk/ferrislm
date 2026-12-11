//! Multimodal `MediaRef` / `AttachmentStore` marker extraction, bounded `sha256 -> Arc<str>`
//! Base64 caching, and strongly-typed `OpenAI`, Gemini, and Anthropic wire block serializers (`L177.A.1`).

use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, OnceLock},
};

use serde::{Deserialize, Serialize};

use super::{
    super::{
        remote_wire_types::{
            AnthropicContentBlock, AnthropicMessage, AnthropicMessageContent, AnthropicRequestBody,
            AnthropicThinkingPayload, AnthropicToolDef, GeminiGenerationConfig, GeminiPart,
            GeminiRequestBody, GeminiSystemInstruction, GeminiToolBundle, OpenAiMessage,
            OpenAiRequestBody, OpenAiToolDef,
        },
        types::encode_standard_base64,
    },
    ROLE_USER,
};
use crate::message::{ContentPart, Message, Role};

const ANTHROPIC_SOURCE_BASE64: &str = "base64";
/// Canonical IANA MIME type for PDF documents (`application/pdf`).
pub const MIME_APPLICATION_PDF: &str = "application/pdf";
const MARKER_PREFIX_IMAGE: &str = "[Image:";
const MARKER_PREFIX_AUDIO: &str = "[Audio:";
const MARKER_PREFIX_VIDEO: &str = "[Video:";
const MARKER_PREFIX_DOCUMENT: &str = "[Document:";
const MARKER_PREFIX_FILE: &str = "[File:";
const MARKER_SHA256_KEY: &str = "sha256=";
const DEFAULT_AUDIO_FORMAT_WAV: &str = "wav";

/// Maximum number of encoded media blobs retained in the process-wide Base64 cache (`32`).
pub const MAX_BASE64_CACHE_ENTRIES: usize = 32;
/// Maximum total encoded Base64 string bytes retained in the process-wide Base64 cache (`64 MiB`).
pub const MAX_BASE64_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Modality classification extracted from a multimodal attachment marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParsedMediaKind {
    /// Raster image (`image/png`, `image/jpeg`, `image/webp`, `image/gif`).
    Image,
    /// Audio clip (`audio/wav`, `audio/mpeg`, `audio/ogg`, `audio/flac`, `audio/webm`).
    Audio,
    /// Video container (`video/mp4`, `video/webm`).
    Video,
    /// Document attachment (`application/pdf`).
    Document,
}

impl ParsedMediaKind {
    /// Human-readable label for text fallback formatting.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Image => "Image",
            Self::Audio => "Audio",
            Self::Video => "Video",
            Self::Document => "Document",
        }
    }
}

/// Ordered text or binary media segment extracted from a user message text part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedMediaSegment {
    /// Plain UTF-8 text span outside media markers.
    Text(String),
    /// Resolved media attachment with clean MIME type and cached Base64 payload.
    Media {
        /// Modality kind.
        kind: ParsedMediaKind,
        /// Optional attachment filename when parsed from `[Kind: filename (mime, sha256=...)]`.
        filename: Option<String>,
        /// Clean IANA MIME type (e.g. `"image/png"`, `"audio/wav"`, `"application/pdf"`).
        mime_type: String,
        /// Lowercase 64-char SHA-256 hex digest.
        sha256_hex: String,
        /// Cached standard Base64-encoded payload.
        base64_data: Arc<str>,
    },
}

#[derive(Default)]
struct BoundedBase64Cache {
    order: VecDeque<(String, usize)>,
    map: HashMap<String, Arc<str>>,
    total_bytes: usize,
}

impl BoundedBase64Cache {
    fn get_touch(&mut self, hex_key: &str) -> Option<Arc<str>> {
        let found = self.map.get(hex_key).cloned()?;
        if let Some(pos) = self.order.iter().position(|(k, _)| k == hex_key)
            && let Some(entry) = self.order.remove(pos)
        {
            self.order.push_back(entry);
        }
        Some(found)
    }

    fn insert_bounded(&mut self, hex_key: String, encoded: Arc<str>) {
        let byte_len = encoded.len();
        if byte_len > MAX_BASE64_CACHE_BYTES {
            return;
        }
        if let Some(prev) = self.map.remove(&hex_key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.len());
            self.order.retain(|(k, _)| k != &hex_key);
        }
        while self.order.len() >= MAX_BASE64_CACHE_ENTRIES
            || self.total_bytes.saturating_add(byte_len) > MAX_BASE64_CACHE_BYTES
        {
            let Some((evicted_key, evicted_len)) = self.order.pop_front() else {
                break;
            };
            self.map.remove(&evicted_key);
            self.total_bytes = self.total_bytes.saturating_sub(evicted_len);
        }
        self.total_bytes = self.total_bytes.saturating_add(byte_len);
        self.order.push_back((hex_key.clone(), byte_len));
        self.map.insert(hex_key, encoded);
    }
}

fn global_base64_cache() -> &'static Mutex<BoundedBase64Cache> {
    static CACHE: OnceLock<Mutex<BoundedBase64Cache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedBase64Cache::default()))
}

/// Looks up a previously cached Base64 string by lowercase SHA-256 hex digest.
#[must_use]
pub fn lookup_cached_media_base64(sha256_hex: &str) -> Option<Arc<str>> {
    let key = sha256_hex.trim().to_ascii_lowercase();
    let mut guard = global_base64_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.get_touch(&key)
}

/// Returns the cached `Arc<str>` Base64 encoding for `(sha256_hex, raw_bytes)`, encoding and inserting on miss.
#[must_use]
pub fn get_or_encode_cached_media_base64(sha256_hex: &str, raw_bytes: &[u8]) -> Arc<str> {
    let key = sha256_hex.trim().to_ascii_lowercase();
    if let Some(hit) = lookup_cached_media_base64(&key) {
        return hit;
    }
    let encoded: Arc<str> = Arc::from(encode_standard_base64(raw_bytes));
    let mut guard = global_base64_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.insert_bounded(key, Arc::clone(&encoded));
    encoded
}

/// Returns `true` if any `Role::User` text part in `messages` contains a multimodal SHA-256 marker.
#[must_use]
pub fn messages_contain_media_markers(messages: &[Message]) -> bool {
    messages.iter().any(|msg| {
        msg.role == Role::User
            && msg.content.iter().any(|p| {
                matches!(
                    p,
                    ContentPart::Text(t)
                        if t.contains(MARKER_SHA256_KEY)
                            && [
                                MARKER_PREFIX_IMAGE,
                                MARKER_PREFIX_AUDIO,
                                MARKER_PREFIX_VIDEO,
                                MARKER_PREFIX_DOCUMENT,
                                MARKER_PREFIX_FILE,
                            ]
                            .iter()
                            .any(|m| t.contains(m))
                )
            })
    })
}

fn find_next_marker_prefix(haystack: &str) -> Option<(usize, &'static str, ParsedMediaKind)> {
    [
        (MARKER_PREFIX_IMAGE, ParsedMediaKind::Image),
        (MARKER_PREFIX_AUDIO, ParsedMediaKind::Audio),
        (MARKER_PREFIX_VIDEO, ParsedMediaKind::Video),
        (MARKER_PREFIX_DOCUMENT, ParsedMediaKind::Document),
        (MARKER_PREFIX_FILE, ParsedMediaKind::Document),
    ]
    .into_iter()
    .filter_map(|(prefix, kind)| haystack.find(prefix).map(|idx| (idx, prefix, kind)))
    .min_by_key(|&(idx, _, _)| idx)
}

fn extract_filename_and_clean_mime(
    before_sha: &str,
    has_closing_paren: bool,
) -> Option<(Option<String>, String)> {
    let trimmed = before_sha.trim().trim_end_matches(',').trim();
    if trimmed.is_empty() {
        return None;
    }
    if has_closing_paren && let Some(open_paren) = trimmed.rfind('(') {
        let raw_name = trimmed
            .get(..open_paren)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let candidate_mime = trimmed
            .get(open_paren + 1..)
            .and_then(|s| s.split(',').next())
            .map(str::trim)?;
        if candidate_mime.contains('/') && !candidate_mime.chars().any(char::is_whitespace) {
            return Some((raw_name.map(ToOwned::to_owned), candidate_mime.to_owned()));
        }
    }
    let direct_mime = trimmed.split(',').next()?.trim();
    if direct_mime.contains('/') && !direct_mime.chars().any(char::is_whitespace) {
        return Some((None, direct_mime.to_owned()));
    }
    None
}

/// Callback resolving raw attachment bytes by lowercase SHA-256 hex digest.
pub type MediaBlobResolver<'a> = &'a dyn Fn(&str) -> Option<Vec<u8>>;

fn resolve_media_base64(
    hex_lower: &str,
    fallback_bytes: Option<MediaBlobResolver<'_>>,
) -> Option<Arc<str>> {
    if let Some(cached) = lookup_cached_media_base64(hex_lower) {
        return Some(cached);
    }
    match flm_tokenizer::MediaRef::from_hex(hex_lower) {
        Ok(media_ref) => {
            if let Some(payload) = media_ref.payload_bytes() {
                return Some(get_or_encode_cached_media_base64(hex_lower, &payload));
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, "media marker sha256 hex was not in MediaRef registry");
        }
    }
    let resolver = fallback_bytes?;
    let bytes = resolver(hex_lower)?;
    if bytes.is_empty() {
        return None;
    }
    Some(get_or_encode_cached_media_base64(hex_lower, &bytes))
}

fn try_parse_marker_at(
    slice: &str,
    prefix: &str,
    kind: ParsedMediaKind,
    fallback_bytes: Option<MediaBlobResolver<'_>>,
) -> Option<(ParsedMediaSegment, usize)> {
    let line_end = slice.find('\n').unwrap_or(slice.len());
    let line_slice = slice.get(..line_end)?;
    let after_prefix = line_slice.get(prefix.len()..)?;

    for (rel_sha, _) in after_prefix.match_indices(MARKER_SHA256_KEY) {
        let hex_start = rel_sha + MARKER_SHA256_KEY.len();
        let hex_end = hex_start + flm_tokenizer::plan::media::SHA256_HEX_LEN;
        let Some(hex_slice) = after_prefix.get(hex_start..hex_end) else {
            continue;
        };
        if flm_tokenizer::MediaRef::from_hex(hex_slice).is_err() {
            continue;
        }
        let Some(tail) = after_prefix.get(hex_end..) else {
            continue;
        };
        let tail_ws = tail.trim_start_matches([' ', '\t']);
        let (has_closing_paren, consumed_tail) =
            if let Some(after_paren) = tail_ws.strip_prefix(')') {
                let after_paren_ws = after_paren.trim_start_matches([' ', '\t']);
                if !after_paren_ws.starts_with(']') {
                    continue;
                }
                (true, (tail.len() - after_paren_ws.len()) + 1)
            } else if tail_ws.starts_with(']') {
                (false, (tail.len() - tail_ws.len()) + 1)
            } else {
                continue;
            };
        let Some(before_sha) = after_prefix.get(..rel_sha) else {
            continue;
        };
        let Some((filename, mime_type)) =
            extract_filename_and_clean_mime(before_sha, has_closing_paren)
        else {
            continue;
        };
        let hex_lower = hex_slice.to_ascii_lowercase();
        let Some(base64_data) = resolve_media_base64(&hex_lower, fallback_bytes) else {
            continue;
        };
        let effective_kind = if mime_type.eq_ignore_ascii_case(MIME_APPLICATION_PDF) {
            ParsedMediaKind::Document
        } else {
            kind
        };
        let total_consumed = prefix.len() + hex_end + consumed_tail;
        return Some((
            ParsedMediaSegment::Media {
                kind: effective_kind,
                filename,
                mime_type,
                sha256_hex: hex_lower,
                base64_data,
            },
            total_consumed,
        ));
    }
    None
}

/// Parses a `Role::User` text string into ordered [`ParsedMediaSegment`]s.
///
/// Resolves raw bytes from `MediaRef` or an optional `AttachmentStore` callback and caches Base64 by SHA-256.
#[must_use]
pub fn parse_text_media_segments_with_resolver(
    text: &str,
    fallback_bytes: Option<MediaBlobResolver<'_>>,
) -> (Vec<ParsedMediaSegment>, bool) {
    let mut segments = Vec::new();
    let (mut text_anchor, mut scan_pos, mut found_media) = (0usize, 0usize, false);
    while let Some(rem) = text.get(scan_pos..) {
        let Some((rel_open, prefix, kind)) = find_next_marker_prefix(rem) else {
            break;
        };
        let open_idx = scan_pos + rel_open;
        if let Some(at_open) = text.get(open_idx..)
            && let Some((media_seg, consumed_len)) =
                try_parse_marker_at(at_open, prefix, kind, fallback_bytes)
        {
            if let Some(mut preceding) = text.get(text_anchor..open_idx) {
                if text_anchor > 0 {
                    preceding = preceding
                        .strip_prefix("\r\n")
                        .or_else(|| preceding.strip_prefix('\n'))
                        .unwrap_or(preceding);
                }
                preceding = preceding
                    .strip_suffix("\r\n")
                    .or_else(|| preceding.strip_suffix('\n'))
                    .unwrap_or(preceding);
                if !preceding.is_empty() {
                    segments.push(ParsedMediaSegment::Text(preceding.to_owned()));
                }
            }
            segments.push(media_seg);
            found_media = true;
            scan_pos = open_idx + consumed_len;
            text_anchor = scan_pos;
        } else {
            scan_pos = open_idx + prefix.len();
        }
    }
    if !found_media {
        return (Vec::new(), false);
    }
    if let Some(mut trailing) = text.get(text_anchor..) {
        if text_anchor > 0 {
            trailing = trailing
                .strip_prefix("\r\n")
                .or_else(|| trailing.strip_prefix('\n'))
                .unwrap_or(trailing);
        }
        if !trailing.is_empty() {
            segments.push(ParsedMediaSegment::Text(trailing.to_owned()));
        }
    }
    (segments, true)
}

/// Maps an audio IANA MIME type to `OpenAI`'s `input_audio.format` identifier (`"wav"`, `"mp3"`, etc.).
#[must_use]
pub fn openai_audio_format_from_mime(mime_type: &str) -> String {
    let clean = mime_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match clean.as_str() {
        "audio/mpeg" | "audio/mp3" => "mp3".to_owned(),
        "audio/wav" | "audio/x-wav" | "audio/wave" => DEFAULT_AUDIO_FORMAT_WAV.to_owned(),
        "audio/ogg" => "ogg".to_owned(),
        "audio/flac" | "audio/x-flac" => "flac".to_owned(),
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => "m4a".to_owned(),
        "audio/webm" => "webm".to_owned(),
        "audio/pcm" | "audio/l16" => "pcm16".to_owned(),
        _ => clean
            .strip_prefix("audio/")
            .filter(|s| !s.is_empty())
            .map_or_else(
                || DEFAULT_AUDIO_FORMAT_WAV.to_owned(),
                |s| s.trim_start_matches("x-").to_owned(),
            ),
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct OpenAiImageUrlPayload {
    pub(super) url: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct OpenAiInputAudioPayload {
    pub(super) data: String,
    pub(super) format: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct OpenAiFilePayload {
    pub(super) filename: String,
    pub(super) file_data: String,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "type")]
pub(super) enum OpenAiMultimodalContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: OpenAiImageUrlPayload },
    #[serde(rename = "input_audio")]
    InputAudio {
        input_audio: OpenAiInputAudioPayload,
    },
    #[serde(rename = "file")]
    File { file: OpenAiFilePayload },
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum OpenAiWireMessage<'a> {
    Standard(OpenAiMessage<'a>),
    UserParts {
        role: &'static str,
        content: Vec<OpenAiMultimodalContentPart>,
    },
}

#[derive(Serialize)]
pub(super) struct OpenAiMultimodalRequestBody<'a> {
    pub(super) model: &'a str,
    pub(super) messages: Vec<OpenAiWireMessage<'a>>,
    pub(super) stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) tools: Vec<OpenAiToolDef<'a>>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct GeminiInlineDataPayload {
    #[serde(rename = "mimeType")]
    pub(super) mime_type: String,
    pub(super) data: String,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum GeminiWirePart<'a> {
    Standard(GeminiPart<'a>),
    InlineData {
        #[serde(rename = "inlineData")]
        inline_data: GeminiInlineDataPayload,
    },
}

#[derive(Serialize)]
pub(super) struct GeminiMultimodalContent<'a> {
    pub(super) role: &'static str,
    pub(super) parts: Vec<GeminiWirePart<'a>>,
}

#[derive(Serialize)]
pub(super) struct GeminiMultimodalRequestBody<'a> {
    pub(super) contents: Vec<GeminiMultimodalContent<'a>>,
    #[serde(rename = "generationConfig")]
    pub(super) generation_config: GeminiGenerationConfig,
    #[serde(rename = "systemInstruction", skip_serializing_if = "Option::is_none")]
    pub(super) system_instruction: Option<GeminiSystemInstruction>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) tools: Vec<GeminiToolBundle<'a>>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct AnthropicBase64Source {
    #[serde(rename = "type")]
    pub(super) source_type: String,
    pub(super) media_type: String,
    pub(super) data: String,
}

impl AnthropicBase64Source {
    fn new(media_type: impl Into<String>, data: String) -> Self {
        Self {
            source_type: ANTHROPIC_SOURCE_BASE64.to_owned(),
            media_type: media_type.into(),
            data,
        }
    }
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum AnthropicMediaBlock<'a> {
    Standard(AnthropicContentBlock<'a>),
    Image {
        #[serde(rename = "type")]
        block_type: &'static str,
        source: AnthropicBase64Source,
    },
    Document {
        #[serde(rename = "type")]
        block_type: &'static str,
        source: AnthropicBase64Source,
    },
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum AnthropicWireMessage<'a> {
    Standard(AnthropicMessage<'a>),
    UserMedia {
        role: &'static str,
        content: Vec<AnthropicMediaBlock<'a>>,
    },
}

#[derive(Serialize)]
pub(super) struct AnthropicMultimodalRequestBody<'a> {
    pub(super) model: &'a str,
    pub(super) max_tokens: u32,
    pub(super) messages: Vec<AnthropicWireMessage<'a>>,
    pub(super) stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) thinking: Option<AnthropicThinkingPayload>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) temperature: Option<f32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) tools: Vec<AnthropicToolDef<'a>>,
}

fn segments_to_openai_parts(segments: Vec<ParsedMediaSegment>) -> Vec<OpenAiMultimodalContentPart> {
    segments
        .into_iter()
        .map(|seg| match seg {
            ParsedMediaSegment::Text(text) => OpenAiMultimodalContentPart::Text { text },
            ParsedMediaSegment::Media {
                kind: ParsedMediaKind::Image,
                mime_type,
                base64_data,
                ..
            } => OpenAiMultimodalContentPart::ImageUrl {
                image_url: OpenAiImageUrlPayload {
                    url: format!("data:{mime_type};base64,{base64_data}"),
                },
            },
            ParsedMediaSegment::Media {
                kind: ParsedMediaKind::Audio,
                mime_type,
                base64_data,
                ..
            } => OpenAiMultimodalContentPart::InputAudio {
                input_audio: OpenAiInputAudioPayload {
                    format: openai_audio_format_from_mime(&mime_type),
                    data: base64_data.to_string(),
                },
            },
            ParsedMediaSegment::Media {
                kind: ParsedMediaKind::Document,
                filename,
                mime_type,
                base64_data,
                ..
            } if mime_type.eq_ignore_ascii_case(MIME_APPLICATION_PDF) => {
                OpenAiMultimodalContentPart::File {
                    file: OpenAiFilePayload {
                        filename: filename.unwrap_or_else(|| "document.pdf".to_owned()),
                        file_data: format!("data:{MIME_APPLICATION_PDF};base64,{base64_data}"),
                    },
                }
            }
            ParsedMediaSegment::Media {
                kind,
                mime_type,
                base64_data,
                ..
            } => OpenAiMultimodalContentPart::Text {
                text: format!(
                    "[{} ({mime_type}): {} base64 chars omitted from text wire]",
                    kind.label(),
                    base64_data.len()
                ),
            },
        })
        .collect()
}

pub(super) fn upgrade_openai_body_with_media(
    base: OpenAiRequestBody<'_>,
) -> OpenAiMultimodalRequestBody<'_> {
    let messages = base
        .messages
        .into_iter()
        .map(|msg| match msg {
            OpenAiMessage::Text { role, content } if role == ROLE_USER => {
                let (segments, has_media) = parse_text_media_segments_with_resolver(&content, None);
                if has_media {
                    OpenAiWireMessage::UserParts {
                        role,
                        content: segments_to_openai_parts(segments),
                    }
                } else {
                    OpenAiWireMessage::Standard(OpenAiMessage::Text { role, content })
                }
            }
            other => OpenAiWireMessage::Standard(other),
        })
        .collect();
    OpenAiMultimodalRequestBody {
        model: base.model,
        messages,
        stream: base.stream,
        temperature: base.temperature,
        top_p: base.top_p,
        max_tokens: base.max_tokens,
        max_completion_tokens: base.max_completion_tokens,
        tools: base.tools,
    }
}

fn gemini_part_to_wire<'a>(role: &str, part: GeminiPart<'a>) -> Vec<GeminiWirePart<'a>> {
    match part {
        GeminiPart::Text { text } if role == ROLE_USER => {
            let (segments, has_media) = parse_text_media_segments_with_resolver(&text, None);
            if has_media {
                return segments
                    .into_iter()
                    .map(|seg| match seg {
                        ParsedMediaSegment::Text(t) => {
                            GeminiWirePart::Standard(GeminiPart::Text { text: t })
                        }
                        ParsedMediaSegment::Media {
                            mime_type,
                            base64_data,
                            ..
                        } => GeminiWirePart::InlineData {
                            inline_data: GeminiInlineDataPayload {
                                mime_type,
                                data: base64_data.to_string(),
                            },
                        },
                    })
                    .collect();
            }
            vec![GeminiWirePart::Standard(GeminiPart::Text { text })]
        }
        other => vec![GeminiWirePart::Standard(other)],
    }
}

pub(super) fn upgrade_gemini_body_with_media(
    base: GeminiRequestBody<'_>,
) -> GeminiMultimodalRequestBody<'_> {
    let contents = base
        .contents
        .into_iter()
        .map(|entry| GeminiMultimodalContent {
            role: entry.role,
            parts: entry
                .parts
                .into_iter()
                .flat_map(|p| gemini_part_to_wire(entry.role, p))
                .collect(),
        })
        .collect();
    GeminiMultimodalRequestBody {
        contents,
        generation_config: base.generation_config,
        system_instruction: base.system_instruction,
        tools: base.tools,
    }
}

fn segments_to_anthropic_blocks(
    segments: Vec<ParsedMediaSegment>,
) -> Vec<AnthropicMediaBlock<'static>> {
    segments
        .into_iter()
        .map(|seg| match seg {
            ParsedMediaSegment::Text(text) => {
                AnthropicMediaBlock::Standard(AnthropicContentBlock::Text { text })
            }
            ParsedMediaSegment::Media {
                kind: ParsedMediaKind::Document | ParsedMediaKind::Image,
                mime_type,
                base64_data,
                ..
            } if mime_type.eq_ignore_ascii_case(MIME_APPLICATION_PDF) => {
                AnthropicMediaBlock::Document {
                    block_type: "document",
                    source: AnthropicBase64Source::new(
                        MIME_APPLICATION_PDF,
                        base64_data.to_string(),
                    ),
                }
            }
            ParsedMediaSegment::Media {
                kind: ParsedMediaKind::Image,
                mime_type,
                base64_data,
                ..
            } => AnthropicMediaBlock::Image {
                block_type: "image",
                source: AnthropicBase64Source::new(mime_type, base64_data.to_string()),
            },
            ParsedMediaSegment::Media {
                kind,
                filename,
                mime_type,
                base64_data,
                ..
            } => {
                let name_label = filename
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map_or_else(String::new, |n| format!(" '{n}'"));
                AnthropicMediaBlock::Standard(AnthropicContentBlock::Text {
                    text: format!(
                        "[{} attachment{name_label} ({mime_type}): {} base64 chars omitted from Anthropic wire]",
                        kind.label(),
                        base64_data.len()
                    ),
                })
            }
        })
        .collect()
}

pub(super) fn upgrade_anthropic_body_with_media(
    base: AnthropicRequestBody<'_>,
) -> AnthropicMultimodalRequestBody<'_> {
    let messages = base
        .messages
        .into_iter()
        .map(|msg| match msg {
            AnthropicMessage {
                role,
                content: AnthropicMessageContent::Text(text),
            } if role == ROLE_USER => {
                let (segments, has_media) = parse_text_media_segments_with_resolver(&text, None);
                if has_media {
                    AnthropicWireMessage::UserMedia {
                        role,
                        content: segments_to_anthropic_blocks(segments),
                    }
                } else {
                    AnthropicWireMessage::Standard(AnthropicMessage {
                        role,
                        content: AnthropicMessageContent::Text(text),
                    })
                }
            }
            AnthropicMessage {
                role,
                content: AnthropicMessageContent::Blocks(blocks),
            } if role == ROLE_USER => {
                let mut out_blocks: Vec<AnthropicMediaBlock<'_>> = Vec::new();
                let mut upgraded = false;
                for blk in blocks {
                    match blk {
                        AnthropicContentBlock::Text { text } => {
                            let (segments, has_media) =
                                parse_text_media_segments_with_resolver(&text, None);
                            if has_media {
                                upgraded = true;
                                out_blocks.extend(segments_to_anthropic_blocks(segments));
                            } else {
                                out_blocks.push(AnthropicMediaBlock::Standard(
                                    AnthropicContentBlock::Text { text },
                                ));
                            }
                        }
                        other => out_blocks.push(AnthropicMediaBlock::Standard(other)),
                    }
                }
                if upgraded {
                    AnthropicWireMessage::UserMedia {
                        role,
                        content: out_blocks,
                    }
                } else {
                    let restored: Vec<AnthropicContentBlock<'_>> = out_blocks
                        .into_iter()
                        .filter_map(|b| match b {
                            AnthropicMediaBlock::Standard(std_blk) => Some(std_blk),
                            _ => None,
                        })
                        .collect();
                    AnthropicWireMessage::Standard(AnthropicMessage {
                        role,
                        content: AnthropicMessageContent::Blocks(restored),
                    })
                }
            }
            other => AnthropicWireMessage::Standard(other),
        })
        .collect();
    AnthropicMultimodalRequestBody {
        model: base.model,
        max_tokens: base.max_tokens,
        messages,
        stream: base.stream,
        system: base.system,
        thinking: base.thinking,
        temperature: base.temperature,
        tools: base.tools,
    }
}
