//! Drag-and-drop media path normalization, magic-byte MIME verification (including EBML `WebM`
//! audio vs video track probing), and `MediaRef` payload registration (`L106.H.2`, `L209.A`).

#![forbid(unsafe_code)]

use std::path::Path;

use flm_common::Result;
use flm_config::expand_tilde;

const SUPPORTED_MEDIA_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "webp", "wav", "mp3", "ogg", "flac", "m4a", "mp4", "webm",
];
const RIFF_MIN_HEADER_LEN: usize = 12;
const RIFF_FOURCC_START: usize = 8;
const MP3_FRAME_SYNC_FIRST_BYTE: u8 = 0xFF;
const MP3_FRAME_SYNC_SECOND_MASK: u8 = 0xE0;
const ISO_BMFF_FTYP_START: usize = 4;
const ISO_BMFF_FTYP_END: usize = 8;
const ISO_BMFF_BRAND_END: usize = 12;
const MAGIC_FTYP: &[u8; 4] = b"ftyp";
const MAGIC_FTYP_M4A_BRAND: &[u8; 4] = b"M4A ";
const MAGIC_EBML_WEBM: &[u8; 4] = b"\x1A\x45\xDF\xA3";
const EXT_M4A: &str = "m4a";
const MIME_PREFIX_IMAGE: &str = "image/";
const MIME_PREFIX_VIDEO: &str = "video/";
const EBML_MAX_PROBE_BYTES: usize = 64 * 1024;
const EBML_MAX_VINT_BYTES: usize = 8;
const EBML_MAX_VINT_BITS: u32 = 8;
const EBML_MAX_SCAN_DEPTH: usize = 4;
const EBML_ID_SEGMENT: u64 = 0x1853_8067;
const EBML_ID_TRACKS: u64 = 0x1654_AE6B;
const EBML_ID_TRACK_ENTRY: u64 = 0xAE;
const EBML_ID_TRACK_TYPE: u64 = 0x83;
const EBML_TRACK_TYPE_VIDEO: u64 = 1;
const EBML_TRACK_TYPE_AUDIO: u64 = 2;

/// Result of extracting dropped or inline media paths from a prompt (`L106.H.2`, `L209.A`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedPromptMedia {
    /// Cleaned user text prompt with media file paths stripped out.
    pub prompt_text: String,
    /// Verified multimodal content parts (`ContentPart::Image` / `Audio` / `Video`).
    pub content_parts: Vec<flm_tokenizer::ContentPart>,
    /// Content-addressed attachment references (`AttachmentRef`) alongside their raw file bytes.
    pub attachments: Vec<(flm_chat::AttachmentRef, Vec<u8>)>,
}

/// Unescapes shell-escaped characters (`\ `, `\(`, `\)`, `\[`, `\]`, `\'`, `\"`, `\\`) and strips
/// matching outer single/double quotes from a terminal drag-and-drop file path (`L106.H.2`).
#[must_use]
pub fn normalize_dropped_file_path(raw: &str) -> String {
    let trimmed = raw.trim();
    let unquoted = if (trimmed.starts_with('\'') && trimmed.ends_with('\'') && trimmed.len() >= 2)
        || (trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2)
    {
        trimmed
            .get(1..trimmed.len().saturating_sub(1))
            .unwrap_or(trimmed)
    } else {
        trimmed
    };

    let mut out = String::with_capacity(unquoted.len());
    let mut chars = unquoted.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\'
            && let Some(&next_ch) = chars.peek()
            && matches!(next_ch, ' ' | '(' | ')' | '[' | ']' | '\'' | '"' | '\\')
        {
            out.push(next_ch);
            chars.next();
            continue;
        }
        out.push(ch);
    }
    out
}

/// Unwraps `"""..."""` multiline delimiters if present (`L106.H.2`).
#[must_use]
pub fn unwrap_triple_quoted_prompt(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(after_open) = trimmed.strip_prefix("\"\"\"")
        && let Some(inner) = after_open.strip_suffix("\"\"\"")
    {
        return inner.trim_matches(['\r', '\n']).to_owned();
    }
    raw.to_owned()
}

fn read_ebml_vint(bytes: &[u8], pos: usize, strip_marker: bool) -> Option<(u64, usize, bool)> {
    let first = *bytes.get(pos)?;
    if first == 0 {
        return None;
    }
    let width_u32 = first.leading_zeros().saturating_add(1);
    let width = width_u32 as usize;
    let slice = bytes.get(pos..pos.saturating_add(width))?;
    let mut val = if strip_marker {
        let mask = if width_u32 >= EBML_MAX_VINT_BITS {
            0_u8
        } else {
            0xFF_u8 >> width_u32
        };
        u64::from(first & mask)
    } else {
        u64::from(first)
    };
    for &b in slice.get(1..).unwrap_or(&[]) {
        val = (val << 8) | u64::from(b);
    }
    let unknown = strip_marker && val == (1_u64 << width_u32.saturating_mul(7)).saturating_sub(1);
    Some((val, pos.saturating_add(width), unknown))
}

fn scan_ebml_tracks(bytes: &[u8], range: (usize, usize), depth: usize, flags: &mut (bool, bool)) {
    if depth > EBML_MAX_SCAN_DEPTH {
        return;
    }
    let (mut pos, end) = range;
    while pos < end {
        let Some((id, after_id, _)) = read_ebml_vint(bytes, pos, false) else {
            break;
        };
        let Some((size, body_start, unknown)) = read_ebml_vint(bytes, after_id, true) else {
            break;
        };
        let body_end = if unknown {
            end
        } else {
            body_start
                .saturating_add(usize::try_from(size).unwrap_or(end))
                .min(end)
        };
        match id {
            EBML_ID_SEGMENT | EBML_ID_TRACKS | EBML_ID_TRACK_ENTRY => {
                scan_ebml_tracks(
                    bytes,
                    (body_start, body_end),
                    depth.saturating_add(1),
                    flags,
                );
            }
            EBML_ID_TRACK_TYPE => {
                if let Some(p) = bytes.get(body_start..body_end)
                    && !p.is_empty()
                    && p.len() <= EBML_MAX_VINT_BYTES
                {
                    let tt = p.iter().fold(0_u64, |acc, &b| (acc << 8) | u64::from(b));
                    if tt == EBML_TRACK_TYPE_VIDEO {
                        flags.0 = true;
                    } else if tt == EBML_TRACK_TYPE_AUDIO {
                        flags.1 = true;
                    }
                }
            }
            _ => {}
        }
        if body_end <= pos {
            break;
        }
        pos = body_end;
    }
}

fn classify_webm_mime(data: &[u8]) -> &'static str {
    let limit = data.len().min(EBML_MAX_PROBE_BYTES);
    let mut flags = (false, false);
    scan_ebml_tracks(data, (0, limit), 0, &mut flags);
    if flags.0 {
        return flm_chat::attachments::MIME_VIDEO_WEBM;
    }
    if flags.1 {
        return flm_chat::attachments::MIME_AUDIO_WEBM;
    }
    let win = data.get(..limit).unwrap_or(data);
    let audio_codec = win.windows(6).any(|w| w == b"A_OPUS" || w == b"A_VORB");
    let video_codec = win
        .windows(5)
        .any(|w| w == b"V_VP8" || w == b"V_VP9" || w == b"V_AV1");
    if audio_codec && !video_codec {
        flm_chat::attachments::MIME_AUDIO_WEBM
    } else {
        flm_chat::attachments::MIME_VIDEO_WEBM
    }
}

fn has_supported_media_extension(path_str: &str) -> bool {
    let Some(ext) = Path::new(path_str).extension().and_then(|e| e.to_str()) else {
        return false;
    };
    SUPPORTED_MEDIA_EXTENSIONS
        .iter()
        .any(|supported| ext.eq_ignore_ascii_case(supported))
}

fn split_first_shell_token(line: &str) -> (&str, &str) {
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return ("", "");
    }
    let mut in_quote: Option<char> = None;
    let mut escaped = false;

    for (idx, ch) in trimmed.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quote != Some('\'') {
            escaped = true;
            continue;
        }
        if let Some(q) = in_quote {
            if ch == q {
                in_quote = None;
            }
            continue;
        }
        if ch == '\'' || ch == '"' {
            in_quote = Some(ch);
            continue;
        }
        if ch.is_whitespace() {
            return (
                trimmed.get(..idx).unwrap_or(trimmed),
                trimmed.get(idx..).unwrap_or("").trim_start(),
            );
        }
    }
    (trimmed, "")
}

fn tokenize_shell_escaped_spans(line: &str) -> Vec<(usize, usize, String)> {
    let mut spans = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
            i = i.saturating_add(1);
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut in_quote: Option<u8> = None;
        let mut escaped = false;
        while let Some(&b) = bytes.get(i) {
            if escaped {
                escaped = false;
                i = i.saturating_add(1);
                continue;
            }
            if b == b'\\' && in_quote != Some(b'\'') {
                escaped = true;
                i = i.saturating_add(1);
                continue;
            }
            if let Some(q) = in_quote {
                if b == q {
                    in_quote = None;
                }
                i = i.saturating_add(1);
                continue;
            }
            if b == b'\'' || b == b'"' {
                in_quote = Some(b);
                i = i.saturating_add(1);
                continue;
            }
            if b.is_ascii_whitespace() {
                break;
            }
            i = i.saturating_add(1);
        }
        if let Some(raw_tok) = line.get(start..i) {
            spans.push((start, i, normalize_dropped_file_path(raw_tok)));
        }
    }
    spans
}

/// Returns `true` when a line starting with `/` is actually a dropped local file path or media path
/// rather than an interactive slash command (`L106.H.2`).
#[must_use]
pub fn is_dropped_file_start(line: &str) -> bool {
    let (first_raw, _rest) = split_first_shell_token(line);
    if first_raw.is_empty() {
        return false;
    }
    let normalized = normalize_dropped_file_path(first_raw);
    if !normalized.starts_with('/') && !normalized.starts_with("~/") {
        return false;
    }
    let expanded = expand_tilde(Path::new(&normalized));
    expanded.is_file() || has_supported_media_extension(&normalized)
}

/// Verifies that `data` starts with valid MIME magic bytes for supported media containers (`L106.H.2`, `L209.A`).
///
/// Recognizes images (`.png`, `.jpg`, `.jpeg`, `.webp`), audio (`.wav`, `.mp3`, `.ogg`, `.flac`,
/// `.m4a`, audio-only `.webm`), and video (`.mp4`, video `.webm`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the magic bytes do not match any supported media type.
pub fn verify_media_magic_bytes(data: &[u8], path: &Path) -> Result<&'static str> {
    if data.starts_with(flm_chat::attachments::MAGIC_PNG) {
        return Ok(flm_chat::attachments::MIME_PNG);
    }
    if data.starts_with(flm_chat::attachments::MAGIC_JPEG) {
        return Ok(flm_chat::attachments::MIME_JPEG);
    }
    if data.len() >= RIFF_MIN_HEADER_LEN && data.starts_with(flm_chat::attachments::MAGIC_RIFF) {
        if data.get(RIFF_FOURCC_START..RIFF_MIN_HEADER_LEN)
            == Some(flm_chat::attachments::MAGIC_WEBP)
        {
            return Ok(flm_chat::attachments::MIME_WEBP);
        }
        if data.get(RIFF_FOURCC_START..RIFF_MIN_HEADER_LEN)
            == Some(flm_chat::attachments::MAGIC_WAVE)
        {
            return Ok(flm_chat::attachments::MIME_AUDIO_WAV);
        }
    }
    if data.starts_with(flm_chat::attachments::MAGIC_ID3)
        || (data.first() == Some(&MP3_FRAME_SYNC_FIRST_BYTE)
            && data
                .get(1)
                .is_some_and(|b| (b & MP3_FRAME_SYNC_SECOND_MASK) == MP3_FRAME_SYNC_SECOND_MASK))
    {
        return Ok(flm_chat::attachments::MIME_AUDIO_MPEG);
    }
    if data.starts_with(flm_chat::attachments::MAGIC_OGGS) {
        return Ok(flm_chat::attachments::MIME_AUDIO_OGG);
    }
    if data.starts_with(flm_chat::attachments::MAGIC_FLAC) {
        return Ok(flm_chat::attachments::MIME_AUDIO_FLAC);
    }
    if data.len() >= ISO_BMFF_FTYP_END
        && data.get(ISO_BMFF_FTYP_START..ISO_BMFF_FTYP_END) == Some(MAGIC_FTYP.as_slice())
    {
        let is_m4a_ext = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case(EXT_M4A));
        let is_m4a_brand = data.get(ISO_BMFF_FTYP_END..ISO_BMFF_BRAND_END)
            == Some(MAGIC_FTYP_M4A_BRAND.as_slice());
        if is_m4a_ext || is_m4a_brand {
            return Ok(flm_chat::attachments::MIME_AUDIO_MP4);
        }
        return Ok(flm_chat::attachments::MIME_VIDEO_MP4);
    }
    if data.starts_with(MAGIC_EBML_WEBM) {
        return Ok(classify_webm_mime(data));
    }
    Err(flm_common::Error::Config(format!(
        "file '{}' failed MIME magic byte verification (expected image/png, image/jpeg, image/webp, audio/wav, audio/mpeg, audio/ogg, audio/flac, audio/mp4, audio/webm, video/mp4, or video/webm)",
        path.display()
    )))
}

/// Extracts dropped or inline media file paths from `raw_line`.
///
/// Verifies MIME magic bytes (including EBML track classification for `.webm`), registers raw
/// payload bytes in [`flm_tokenizer::MediaRef`], strips the paths from the text prompt, and
/// builds [`flm_tokenizer::ContentPart::Image`] / `Audio` / `Video` attachments (`L106.H.2`, `L209.A`).
///
/// # Errors
/// Returns [`flm_common::Error`] if a referenced media file cannot be read or fails MIME magic verification.
pub fn extract_dropped_media_from_prompt(raw_line: &str) -> Result<ExtractedPromptMedia> {
    let unwrapped = unwrap_triple_quoted_prompt(raw_line);
    let spans = tokenize_shell_escaped_spans(&unwrapped);
    let mut remove_ranges: Vec<(usize, usize)> = Vec::new();
    let mut content_parts = Vec::new();
    let mut attachments = Vec::new();

    for (start, end, normalized) in spans {
        let candidate_path = expand_tilde(Path::new(&normalized));
        let is_candidate = has_supported_media_extension(&normalized)
            && (normalized.starts_with('/')
                || normalized.starts_with("./")
                || normalized.starts_with("../")
                || normalized.starts_with("~/")
                || candidate_path.is_file());
        if !is_candidate {
            continue;
        }
        if !candidate_path.is_file() {
            return Err(flm_common::Error::Config(format!(
                "dropped media file does not exist: {}",
                candidate_path.display()
            )));
        }
        let bytes = std::fs::read(&candidate_path).map_err(flm_common::Error::Io)?;
        let mime_type = verify_media_magic_bytes(&bytes, &candidate_path)?;
        let media_ref = flm_tokenizer::MediaRef::from_bytes(&bytes);
        let sha256_hex = media_ref.to_hex();
        let part = if mime_type.starts_with(MIME_PREFIX_IMAGE) {
            flm_tokenizer::ContentPart::Image(media_ref)
        } else if mime_type.starts_with(MIME_PREFIX_VIDEO) {
            flm_tokenizer::ContentPart::Video(media_ref)
        } else {
            flm_tokenizer::ContentPart::Audio(media_ref)
        };
        let file_name = candidate_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("attachment")
            .to_owned();
        let att_ref = flm_chat::AttachmentRef {
            hash: sha256_hex,
            name: file_name,
            mime_type: mime_type.to_owned(),
            size_bytes: bytes.len() as u64,
        };
        content_parts.push(part);
        attachments.push((att_ref, bytes));
        remove_ranges.push((start, end));
    }

    if remove_ranges.is_empty() {
        return Ok(ExtractedPromptMedia {
            prompt_text: unwrapped.trim().to_owned(),
            content_parts,
            attachments,
        });
    }

    let mut cleaned = String::with_capacity(unwrapped.len());
    let mut cursor = 0usize;
    for (start, end) in remove_ranges {
        if start > cursor
            && let Some(seg) = unwrapped.get(cursor..start)
        {
            cleaned.push_str(seg);
        }
        cursor = end;
    }
    if cursor < unwrapped.len()
        && let Some(tail) = unwrapped.get(cursor..)
    {
        cleaned.push_str(tail);
    }

    Ok(ExtractedPromptMedia {
        prompt_text: cleaned.trim().to_owned(),
        content_parts,
        attachments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_MP3_ID3: &[u8] = b"ID3\x03\x00\x00\x00\x00\x00\x00frame-data";
    const SAMPLE_MP3_SYNC: &[u8] = &[0xFF, 0xFB, 0x90, 0x00, 0x11, 0x22];
    const SAMPLE_OGG: &[u8] = b"OggS\x00\x02\x00\x00\x00\x00\x00\x00";
    const SAMPLE_FLAC: &[u8] = b"fLaC\x00\x00\x00\x22\x10\x00\x10\x00";
    const SAMPLE_M4A: &[u8] = b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00M4A isom";
    const SAMPLE_MP4: &[u8] = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom";
    const SAMPLE_WEBM: &[u8] = b"\x1A\x45\xDF\xA3\x9F\x42\x86\x81\x01";
    const SAMPLE_WEBM_AUDIO_ONLY: &[u8] = &[
        0x1A, 0x45, 0xDF, 0xA3, 0x84, 0x42, 0x86, 0x81, 0x01, 0x18, 0x53, 0x80, 0x67, 0x01, 0xFF,
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x16, 0x54, 0xAE, 0x6B, 0x85, 0xAE, 0x83, 0x83, 0x81,
        0x02,
    ];
    const SAMPLE_WEBM_VIDEO_AND_AUDIO: &[u8] = &[
        0x1A, 0x45, 0xDF, 0xA3, 0x84, 0x42, 0x86, 0x81, 0x01, 0x18, 0x53, 0x80, 0x67, 0x90, 0x16,
        0x54, 0xAE, 0x6B, 0x8A, 0xAE, 0x83, 0x83, 0x81, 0x02, 0xAE, 0x83, 0x83, 0x81, 0x01,
    ];

    #[test]
    fn test_extended_media_magic_bytes_and_payload_registration() -> Result<()> {
        let dir = tempfile::tempdir().map_err(flm_common::Error::Io)?;
        let cases: [(&str, &[u8], &str, bool); 9] = [
            (
                "clip_id3.mp3",
                SAMPLE_MP3_ID3,
                flm_chat::attachments::MIME_AUDIO_MPEG,
                false,
            ),
            (
                "clip_sync.mp3",
                SAMPLE_MP3_SYNC,
                flm_chat::attachments::MIME_AUDIO_MPEG,
                false,
            ),
            (
                "voice.ogg",
                SAMPLE_OGG,
                flm_chat::attachments::MIME_AUDIO_OGG,
                false,
            ),
            (
                "lossless.flac",
                SAMPLE_FLAC,
                flm_chat::attachments::MIME_AUDIO_FLAC,
                false,
            ),
            (
                "memo.m4a",
                SAMPLE_M4A,
                flm_chat::attachments::MIME_AUDIO_MP4,
                false,
            ),
            (
                "demo.mp4",
                SAMPLE_MP4,
                flm_chat::attachments::MIME_VIDEO_MP4,
                true,
            ),
            (
                "capture.webm",
                SAMPLE_WEBM,
                flm_chat::attachments::MIME_VIDEO_WEBM,
                true,
            ),
            (
                "dictation.webm",
                SAMPLE_WEBM_AUDIO_ONLY,
                flm_chat::attachments::MIME_AUDIO_WEBM,
                false,
            ),
            (
                "screen.webm",
                SAMPLE_WEBM_VIDEO_AND_AUDIO,
                flm_chat::attachments::MIME_VIDEO_WEBM,
                true,
            ),
        ];

        for (file_name, payload, expected_mime, expect_video) in cases {
            let file_path = dir.path().join(file_name);
            std::fs::write(&file_path, payload).map_err(flm_common::Error::Io)?;
            assert!(has_supported_media_extension(&file_path.to_string_lossy()));
            assert_eq!(
                verify_media_magic_bytes(payload, &file_path)?,
                expected_mime
            );
            let extracted = extract_dropped_media_from_prompt(&format!(
                "{} Inspect this",
                file_path.display()
            ))?;
            assert_eq!(extracted.prompt_text, "Inspect this");
            let Some(part) = extracted.content_parts.first() else {
                return Err(flm_common::Error::Config("missing content part".to_owned()));
            };
            let media_ref = match part {
                flm_tokenizer::ContentPart::Video(mref) if expect_video => *mref,
                flm_tokenizer::ContentPart::Audio(mref) if !expect_video => *mref,
                other => {
                    return Err(flm_common::Error::Config(format!(
                        "unexpected ContentPart for {file_name}: {other:?}"
                    )));
                }
            };
            assert_eq!(media_ref.payload_bytes().as_deref(), Some(payload));
        }
        Ok(())
    }
}
