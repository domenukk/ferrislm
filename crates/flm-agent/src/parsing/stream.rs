//! Streaming utilities and re-exports for agent generation and tool parsing.

pub use crate::parser::{
    ParsedToolCall, StreamEvent, StreamingToolParser, TAG_THINK_END, TAG_THINK_START,
    TAG_TOOL_CALL_END, TAG_TOOL_CALL_START, TAG_TOOL_RESPONSE_END, TAG_TOOL_RESPONSE_START,
    ToolCallDelta, parse_tool_calls, parse_tool_calls_with_offset, repair_json,
};

#[inline]
const fn is_clean_printable_ascii_byte(byte: u8) -> bool {
    (byte >= b' ' && byte <= b'~') || matches!(byte, b'\n' | b'\r' | b'\t')
}

#[inline]
const fn is_unprintable_artifact_char(ch: char) -> bool {
    (ch.is_control() && !matches!(ch, '\n' | '\r' | '\t'))
        || ch == '\u{FFFD}'
        || matches!(ch, '\u{E000}'..='\u{F8FF}')
}

/// Strips unprintable control and artifact codepoints from streamed display text.
///
/// Fast-paths clean ASCII byte slices without UTF-8 scalar decoding, and mutates `text`
/// in place (`String::retain`) with zero heap allocation when artifact codepoints are stripped.
#[must_use]
pub fn sanitize_stream_display_text(mut text: String) -> String {
    if text
        .as_bytes()
        .iter()
        .copied()
        .all(is_clean_printable_ascii_byte)
        || !text.chars().any(is_unprintable_artifact_char)
    {
        return text;
    }
    text.retain(|ch| !is_unprintable_artifact_char(ch));
    text
}

#[cfg(test)]
mod tests {
    use super::sanitize_stream_display_text;

    #[test]
    fn preserves_clean_unicode_and_whitespace_without_artifacts() {
        let clean = "Line 1\n\tLine 2 — Rust & WebGPU 🦀".to_owned();
        assert_eq!(sanitize_stream_display_text(clean.clone()), clean);

        let dirty = "ua\u{0013},C\u{001f}i6\u{fffd}\u{e000}\nnext".to_owned();
        assert_eq!(sanitize_stream_display_text(dirty), "ua,Ci6\nnext");
    }
}
