//! Inline media marker parsing (`[Image:/Audio:/Video: ... sha256=...]`,
//! `<attachment ... mime_type="..." hash="..." />`) and sentinel substitution (`Track L209.A`).

#![forbid(unsafe_code)]

use crate::{
    chat_template::{ChatMessage, ContentPart},
    plan::{MediaKind, MediaRef, media::SHA256_HEX_LEN},
};

/// Private-use Unicode prefix marking an indexed inline media sentinel inside a chat template.
pub const SENTINEL_PREFIX: &str = "\u{E000}FLM_MEDIA_SLOT_";

/// Private-use Unicode suffix terminating an indexed inline media sentinel.
pub const SENTINEL_SUFFIX: &str = "\u{E001}";

const BRACKET_IMAGE_PREFIX: &str = "[Image:";
const BRACKET_AUDIO_PREFIX: &str = "[Audio:";
const BRACKET_VIDEO_PREFIX: &str = "[Video:";
const BRACKET_CLOSE: char = ']';
const SHA256_FIELD_PREFIX: &str = "sha256=";

const XML_ATTACHMENT_PREFIX: &str = "<attachment";
const XML_ATTR_MIME_TYPE: &str = "mime_type";
const XML_ATTR_MIME: &str = "mime";
const XML_ATTR_HASH: &str = "hash";
const XML_ATTR_SHA256: &str = "sha256";
const MIME_PREFIX_IMAGE: &str = "image/";
const MIME_PREFIX_AUDIO: &str = "audio/";
const MIME_PREFIX_VIDEO: &str = "video/";

/// Extracted media attachment paired with optional inline raw payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingMediaAttachment {
    /// Modality kind (`Image`, `Audio`, or `Video`).
    pub kind: MediaKind,
    /// Content-addressed [`MediaRef`].
    pub media_ref: MediaRef,
    /// Optional inline decoded bytes (`data:...;base64,...`, raw base64, or CLI file bytes).
    pub inline_bytes: Option<Vec<u8>>,
}

/// Format the private-use Unicode sentinel for slot `idx`.
#[must_use]
pub fn sentinel_for_index(idx: usize) -> String {
    format!("{SENTINEL_PREFIX}{idx}{SENTINEL_SUFFIX}")
}

/// Fast check for whether `text` might contain a bracketed (`[Image:/Audio:/Video: ...]`) or
/// self-closing XML (`<attachment ... />`) inline media marker.
#[must_use]
pub fn text_has_inline_media_marker(text: &str) -> bool {
    text.contains(BRACKET_IMAGE_PREFIX)
        || text.contains(BRACKET_AUDIO_PREFIX)
        || text.contains(BRACKET_VIDEO_PREFIX)
        || text.contains(XML_ATTACHMENT_PREFIX)
}

/// Fast check returning `true` if `messages` carry native media parts or inline media markers.
#[must_use]
pub fn messages_have_inline_media(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|msg| {
        msg.has_media()
            || msg.content.iter().any(|part| match part {
                ContentPart::Text(t) => text_has_inline_media_marker(t),
                ContentPart::Image(_) | ContentPart::Audio(_) | ContentPart::Video(_) => true,
            })
    })
}

fn try_parse_bracket_marker(tail: &str) -> Option<(usize, MediaKind, MediaRef)> {
    let (prefix, kind) = if tail.starts_with(BRACKET_IMAGE_PREFIX) {
        (BRACKET_IMAGE_PREFIX, MediaKind::Image)
    } else if tail.starts_with(BRACKET_AUDIO_PREFIX) {
        (BRACKET_AUDIO_PREFIX, MediaKind::Audio)
    } else if tail.starts_with(BRACKET_VIDEO_PREFIX) {
        (BRACKET_VIDEO_PREFIX, MediaKind::Video)
    } else {
        return None;
    };
    let line_end = tail.find(['\n', '\r']).unwrap_or(tail.len());
    let close_rel = tail.get(..line_end)?.find(BRACKET_CLOSE)?;
    let inner = tail.get(prefix.len()..close_rel)?;
    let sha_rel = inner.find(SHA256_FIELD_PREFIX)?;
    let hex_start = sha_rel.saturating_add(SHA256_FIELD_PREFIX.len());
    let hex_end = hex_start.saturating_add(SHA256_HEX_LEN);
    let hex_slice = inner.get(hex_start..hex_end)?;
    if inner
        .as_bytes()
        .get(hex_end)
        .is_some_and(u8::is_ascii_hexdigit)
    {
        return None;
    }
    let media_ref = match MediaRef::from_hex(hex_slice) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::debug!(
                error = %err,
                "ignoring bracket inline media marker with invalid sha256 hex"
            );
            return None;
        }
    };
    Some((
        close_rel.saturating_add(BRACKET_CLOSE.len_utf8()),
        kind,
        media_ref,
    ))
}

fn classify_media_mime(mime: &str) -> Option<MediaKind> {
    let lower = mime.to_ascii_lowercase();
    if lower.starts_with(MIME_PREFIX_IMAGE) {
        Some(MediaKind::Image)
    } else if lower.starts_with(MIME_PREFIX_AUDIO) {
        Some(MediaKind::Audio)
    } else if lower.starts_with(MIME_PREFIX_VIDEO) {
        Some(MediaKind::Video)
    } else {
        None
    }
}

fn try_parse_xml_attachment_marker(tail: &str) -> Option<(usize, MediaKind, MediaRef)> {
    let after_open = tail.strip_prefix(XML_ATTACHMENT_PREFIX)?;
    if !after_open.starts_with(char::is_whitespace) {
        return None;
    }
    let line_end = after_open.find('\n').unwrap_or(after_open.len());
    let same_line = after_open.get(..line_end)?;
    if same_line.contains('\r') {
        let cr_pos = same_line.find('\r').unwrap_or(same_line.len());
        let before_cr = same_line.get(..cr_pos)?;
        let gt_rel = before_cr.find('>')?;
        return parse_xml_attachment_body(after_open, gt_rel);
    }
    let gt_rel = same_line.find('>')?;
    parse_xml_attachment_body(after_open, gt_rel)
}

fn parse_xml_attachment_body(
    after_open: &str,
    gt_rel: usize,
) -> Option<(usize, MediaKind, MediaRef)> {
    let inside = after_open.get(..gt_rel)?.trim_end();
    if inside.contains('<') || !inside.ends_with('/') {
        return None;
    }
    let mut attrs = inside.trim_end_matches('/');
    let (mut kind_opt, mut ref_opt) = (None, None);
    while let Some(eq_idx) = attrs.find('=') {
        let key = attrs
            .get(..eq_idx)?
            .split_whitespace()
            .next_back()
            .unwrap_or("");
        let val_rest = attrs.get(eq_idx.saturating_add(1)..)?.trim_start();
        let quote = val_rest.chars().next()?;
        if quote != '"' && quote != '\'' {
            break;
        }
        let inner_val = val_rest.get(1..)?;
        let close_q = inner_val.find(quote)?;
        let val = inner_val.get(..close_q)?.trim();
        if key.eq_ignore_ascii_case(XML_ATTR_MIME_TYPE) || key.eq_ignore_ascii_case(XML_ATTR_MIME) {
            kind_opt = classify_media_mime(val);
        } else if key.eq_ignore_ascii_case(XML_ATTR_HASH)
            || key.eq_ignore_ascii_case(XML_ATTR_SHA256)
        {
            ref_opt = match MediaRef::from_hex(val) {
                Ok(parsed) => Some(parsed),
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "ignoring XML attachment marker with invalid sha256 hex"
                    );
                    None
                }
            };
        }
        attrs = inner_val.get(close_q.saturating_add(1)..).unwrap_or("");
    }
    Some((
        XML_ATTACHMENT_PREFIX
            .len()
            .saturating_add(gt_rel)
            .saturating_add(1),
        kind_opt?,
        ref_opt?,
    ))
}

fn find_next_marker_candidate(slice: &str) -> Option<usize> {
    let candidates = [
        slice.find(BRACKET_IMAGE_PREFIX),
        slice.find(BRACKET_AUDIO_PREFIX),
        slice.find(BRACKET_VIDEO_PREFIX),
        slice.find(XML_ATTACHMENT_PREFIX),
    ];
    candidates.into_iter().flatten().min()
}

/// Parse inline media markers in `text` in left-to-right document order.
///
/// Recognizes `[Image:/Audio:/Video: ... sha256=<64hex>]` and
/// `<attachment ... mime_type="image/|audio/|video/" hash="<64hex>" />`, appends resolved
/// [`PendingMediaAttachment`] entries to `attachments`, and replaces each marker span with its
/// `\u{E000}FLM_MEDIA_SLOT_{idx}\u{E001}` sentinel.
#[must_use]
pub fn replace_inline_media_markers_in_text(
    text: &str,
    attachments: &mut Vec<PendingMediaAttachment>,
) -> String {
    if !text_has_inline_media_marker(text) {
        return text.to_owned();
    }

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;

    while let Some(rest) = text.get(cursor..) {
        let Some(rel) = find_next_marker_candidate(rest) else {
            out.push_str(rest);
            break;
        };
        if let Some(before) = rest.get(..rel) {
            out.push_str(before);
        }
        cursor = cursor.saturating_add(rel);
        let Some(tail) = text.get(cursor..) else {
            break;
        };
        let parsed =
            try_parse_bracket_marker(tail).or_else(|| try_parse_xml_attachment_marker(tail));
        if let Some((consumed, kind, media_ref)) = parsed {
            let slot_idx = attachments.len();
            let inline_bytes = media_ref.payload_bytes().map(|bytes| bytes.to_vec());
            attachments.push(PendingMediaAttachment {
                kind,
                media_ref,
                inline_bytes,
            });
            out.push_str(&sentinel_for_index(slot_idx));
            cursor = cursor.saturating_add(consumed);
        } else if let Some(ch) = tail.chars().next() {
            out.push(ch);
            cursor = cursor.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }

    out
}

/// Replace each `ContentPart::{Image, Audio, Video}` in `messages` with an indexed sentinel
/// `ContentPart::Text` so any chat template preserves exact message & part ordering.
#[must_use]
pub fn substitute_media_parts_with_sentinels(
    messages: &[ChatMessage],
    inline_images: &[Option<Vec<u8>>],
    inline_audios: &[Option<Vec<u8>>],
    inline_videos: &[Option<Vec<u8>>],
) -> (Vec<ChatMessage>, Vec<PendingMediaAttachment>) {
    let mut rewritten = Vec::with_capacity(messages.len());
    let mut attachments = Vec::new();
    let (mut img_cursor, mut aud_cursor, mut vid_cursor) = (0usize, 0usize, 0usize);

    for msg in messages {
        let mut new_parts = Vec::with_capacity(msg.content.len());
        for part in &msg.content {
            match part {
                ContentPart::Text(t) => new_parts.push(ContentPart::Text(t.clone())),
                ContentPart::Image(mref) => {
                    let slot_idx = attachments.len();
                    let inline_bytes = inline_images.get(img_cursor).cloned().flatten();
                    img_cursor = img_cursor.saturating_add(1);
                    attachments.push(PendingMediaAttachment {
                        kind: MediaKind::Image,
                        media_ref: *mref,
                        inline_bytes,
                    });
                    new_parts.push(ContentPart::Text(sentinel_for_index(slot_idx)));
                }
                ContentPart::Audio(mref) => {
                    let slot_idx = attachments.len();
                    let inline_bytes = inline_audios.get(aud_cursor).cloned().flatten();
                    aud_cursor = aud_cursor.saturating_add(1);
                    attachments.push(PendingMediaAttachment {
                        kind: MediaKind::Audio,
                        media_ref: *mref,
                        inline_bytes,
                    });
                    new_parts.push(ContentPart::Text(sentinel_for_index(slot_idx)));
                }
                ContentPart::Video(mref) => {
                    let slot_idx = attachments.len();
                    let inline_bytes = inline_videos.get(vid_cursor).cloned().flatten();
                    vid_cursor = vid_cursor.saturating_add(1);
                    attachments.push(PendingMediaAttachment {
                        kind: MediaKind::Video,
                        media_ref: *mref,
                        inline_bytes,
                    });
                    new_parts.push(ContentPart::Text(sentinel_for_index(slot_idx)));
                }
            }
        }
        let mut next_msg = ChatMessage::new(msg.role, new_parts);
        next_msg
            .reasoning_content
            .clone_from(&msg.reasoning_content);
        next_msg.tool_calls.clone_from(&msg.tool_calls);
        next_msg.tool_call_id.clone_from(&msg.tool_call_id);
        rewritten.push(next_msg);
    }

    (rewritten, attachments)
}

/// Replace typed media parts and inline text media markers across `messages` with sentinels.
///
/// Handles both `ContentPart::{Image, Audio, Video}` and inline markers inside
/// `ContentPart::Text` while resolving payload bytes from [`MediaRef::payload_bytes`].
#[must_use]
pub fn substitute_inline_media_markers_in_messages(
    messages: &[ChatMessage],
) -> (Vec<ChatMessage>, Vec<PendingMediaAttachment>) {
    let mut rewritten = Vec::with_capacity(messages.len());
    let mut attachments = Vec::new();

    for msg in messages {
        let mut new_parts = Vec::with_capacity(msg.content.len());
        for part in &msg.content {
            match part {
                ContentPart::Text(t) => {
                    let replaced = replace_inline_media_markers_in_text(t, &mut attachments);
                    new_parts.push(ContentPart::Text(replaced));
                }
                ContentPart::Image(mref) => {
                    let slot_idx = attachments.len();
                    attachments.push(PendingMediaAttachment {
                        kind: MediaKind::Image,
                        media_ref: *mref,
                        inline_bytes: mref.payload_bytes().map(|b| b.to_vec()),
                    });
                    new_parts.push(ContentPart::Text(sentinel_for_index(slot_idx)));
                }
                ContentPart::Audio(mref) => {
                    let slot_idx = attachments.len();
                    attachments.push(PendingMediaAttachment {
                        kind: MediaKind::Audio,
                        media_ref: *mref,
                        inline_bytes: mref.payload_bytes().map(|b| b.to_vec()),
                    });
                    new_parts.push(ContentPart::Text(sentinel_for_index(slot_idx)));
                }
                ContentPart::Video(mref) => {
                    let slot_idx = attachments.len();
                    attachments.push(PendingMediaAttachment {
                        kind: MediaKind::Video,
                        media_ref: *mref,
                        inline_bytes: mref.payload_bytes().map(|b| b.to_vec()),
                    });
                    new_parts.push(ContentPart::Text(sentinel_for_index(slot_idx)));
                }
            }
        }
        let mut next_msg = ChatMessage::new(msg.role, new_parts);
        next_msg
            .reasoning_content
            .clone_from(&msg.reasoning_content);
        next_msg.tool_calls.clone_from(&msg.tool_calls);
        next_msg.tool_call_id.clone_from(&msg.tool_call_id);
        rewritten.push(next_msg);
    }

    (rewritten, attachments)
}

pub(super) fn split_prompt_by_sentinels(rendered_prompt: &str, count: usize) -> Option<Vec<&str>> {
    let mut spans = Vec::with_capacity(count.saturating_add(1));
    let mut cursor = 0usize;
    for idx in 0..count {
        let marker = sentinel_for_index(idx);
        let rest = rendered_prompt.get(cursor..)?;
        let rel = rest.find(&marker)?;
        let before = rest.get(..rel)?;
        spans.push(before);
        cursor = cursor.saturating_add(rel).saturating_add(marker.len());
    }
    spans.push(rendered_prompt.get(cursor..).unwrap_or(""));
    Some(spans)
}
