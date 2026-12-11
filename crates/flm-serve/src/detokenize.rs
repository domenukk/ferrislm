//! Incremental UTF-8 byte stream decoder for streaming token generation.
//!
//! Enforces TODO L14.6: maintains a partial-byte buffer so emitted streaming
//! deltas are guaranteed to be valid UTF-8. Reassembles multi-byte UTF-8
//! sequences (CJK, emoji, Cyrillic, accented characters) and BPE byte-fallback
//! pieces across arbitrary token boundaries.

#![forbid(unsafe_code)]

use crate::names;

/// Incremental UTF-8 decoder that buffers incomplete byte sequences.
#[derive(Debug, Clone, Default)]
pub struct Utf8ByteDecoder {
    buffer: Vec<u8>,
}

impl Utf8ByteDecoder {
    /// Create a new, empty [`Utf8ByteDecoder`].
    #[must_use]
    pub const fn new() -> Self {
        Self { buffer: Vec::new() }
    }

    /// Feed raw bytes into the decoder, returning any newly completed valid UTF-8 string.
    ///
    /// Incomplete trailing multi-byte sequence bytes remain in the internal buffer.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Option<String> {
        if bytes.is_empty() {
            return None;
        }
        self.buffer.extend_from_slice(bytes);
        self.extract_valid_utf8()
    }

    /// Feed a token string into the decoder.
    ///
    /// Recognizes BPE byte fallback tokens in `<0xXX>` format (where XX is hex)
    /// and appends the raw byte. Regular strings are appended as UTF-8 bytes.
    pub fn feed_token(&mut self, token: &str) -> Option<String> {
        if let Some(byte) = parse_hex_byte_token(token) {
            self.buffer.push(byte);
            self.extract_valid_utf8()
        } else {
            self.feed_bytes(token.as_bytes())
        }
    }

    /// Flush any remaining buffered bytes at end of stream.
    ///
    /// If buffered bytes form valid UTF-8, they are returned. Otherwise,
    /// lossy UTF-8 conversion emits valid characters with replacement markers.
    pub fn flush(&mut self) -> Option<String> {
        if self.buffer.is_empty() {
            return None;
        }
        let s = String::from_utf8_lossy(&self.buffer).into_owned();
        self.buffer.clear();
        Some(s)
    }

    /// Return true if no bytes are pending in the buffer.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    /// Number of bytes currently pending in the partial buffer.
    #[must_use]
    pub const fn pending_len(&self) -> usize {
        self.buffer.len()
    }

    fn extract_valid_utf8(&mut self) -> Option<String> {
        if self.buffer.is_empty() {
            return None;
        }

        match std::str::from_utf8(&self.buffer) {
            Ok(_) => match String::from_utf8(std::mem::take(&mut self.buffer)) {
                Ok(s) => Some(s),
                Err(err) => {
                    tracing::warn!(error = %err, "buffer failed utf-8 conversion after verification");
                    None
                }
            },
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if let Some(error_len) = e.error_len() {
                    let mut s = String::new();
                    if valid_up_to > 0
                        && let Some(slice) = self.buffer.get(..valid_up_to)
                        && let Ok(prefix) = std::str::from_utf8(slice)
                    {
                        s.push_str(prefix);
                    }
                    s.push('\u{FFFD}');
                    let drain_end = valid_up_to + error_len;
                    self.buffer.drain(..drain_end);
                    if let Some(rest) = self.extract_valid_utf8() {
                        s.push_str(&rest);
                    }
                    Some(s)
                } else if valid_up_to > 0 {
                    let prefix = self
                        .buffer
                        .get(..valid_up_to)
                        .and_then(|sl| match std::str::from_utf8(sl) {
                            Ok(s) => Some(s),
                            Err(err) => {
                                tracing::debug!(error = %err, "unexpected UTF-8 error in validated prefix");
                                None
                            }
                        })?
                        .to_owned();
                    self.buffer.drain(..valid_up_to);
                    Some(prefix)
                } else {
                    None
                }
            }
        }
    }
}

fn parse_hex_byte_token(token: &str) -> Option<u8> {
    let hex = token
        .strip_prefix(names::PREFIX_HEX_BYTE_TOKEN)?
        .strip_suffix(names::SUFFIX_HEX_BYTE_TOKEN)?;
    if hex.len() == 2 {
        match u8::from_str_radix(hex, 16) {
            Ok(b) => Some(b),
            Err(err) => {
                tracing::trace!(error = %err, token, "invalid hex byte token");
                None
            }
        }
    } else {
        None
    }
}

/// Incremental UTF-8 and `<think>...</think>` tag stripping stream decoder.
///
/// Reassembles multi-byte UTF-8 sequences and strips reasoning blocks (`<think>...</think>`)
/// across arbitrary streaming token boundaries, returning only visible content deltas.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Default)]
pub struct ContentStreamDecoder {
    utf8: Utf8ByteDecoder,
    parser: flm_agent::StreamingToolParser,
}

#[cfg(not(target_arch = "wasm32"))]
impl ContentStreamDecoder {
    /// Create a new, empty [`ContentStreamDecoder`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            utf8: Utf8ByteDecoder::new(),
            parser: flm_agent::StreamingToolParser::new(),
        }
    }

    /// Feed a token string into the decoder, returning any newly completed visible content deltas.
    pub fn feed_token(&mut self, token: &str) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(valid_str) = self.utf8.feed_token(token) {
            for ev in self.parser.push(&valid_str) {
                if let flm_agent::StreamEvent::Content(text) = ev
                    && !text.is_empty()
                {
                    out.push(text);
                }
            }
        }
        out
    }

    /// Flush any remaining buffered bytes and parser state at end of stream.
    pub fn flush(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(flushed) = self.utf8.flush() {
            for ev in self.parser.push(&flushed) {
                if let flm_agent::StreamEvent::Content(text) = ev
                    && !text.is_empty()
                {
                    out.push(text);
                }
            }
        }
        for ev in self.parser.finish() {
            if let flm_agent::StreamEvent::Content(text) = ev
                && !text.is_empty()
            {
                out.push(text);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ascii_passthrough() {
        let mut decoder = Utf8ByteDecoder::new();
        assert_eq!(decoder.feed_bytes(b"hello "), Some("hello ".to_owned()));
        assert_eq!(decoder.feed_bytes(b"world"), Some("world".to_owned()));
        assert!(decoder.is_empty());
        assert_eq!(decoder.flush(), None);
    }

    #[test]
    fn test_cjk_multi_byte_split_across_tokens() {
        // '中' = [0xE4, 0xB8, 0xAD] (3 bytes)
        let mut decoder = Utf8ByteDecoder::new();
        assert_eq!(decoder.feed_bytes(&[0xE4]), None);
        assert_eq!(decoder.pending_len(), 1);
        assert_eq!(decoder.feed_bytes(&[0xB8]), None);
        assert_eq!(decoder.pending_len(), 2);
        assert_eq!(decoder.feed_bytes(&[0xAD]), Some("中".to_owned()));
        assert!(decoder.is_empty());
    }

    #[test]
    fn test_emoji_split_across_tokens() {
        // '🎉' = [0xF0, 0x9F, 0x8E, 0x89] (4 bytes)
        let mut decoder = Utf8ByteDecoder::new();
        assert_eq!(decoder.feed_bytes(&[0xF0, 0x9F]), None);
        assert_eq!(decoder.pending_len(), 2);
        assert_eq!(decoder.feed_bytes(&[0x8E, 0x89]), Some("🎉".to_owned()));
        assert!(decoder.is_empty());

        // 4 single-byte splits
        assert_eq!(decoder.feed_bytes(&[0xF0]), None);
        assert_eq!(decoder.feed_bytes(&[0x9F]), None);
        assert_eq!(decoder.feed_bytes(&[0x8E]), None);
        assert_eq!(decoder.feed_bytes(&[0x89]), Some("🎉".to_owned()));
        assert!(decoder.is_empty());
    }

    #[test]
    fn test_cyrillic_2_byte_split() {
        // 'П' = [0xD0, 0x9F], 'р' = [0xD1, 0x80]
        let mut decoder = Utf8ByteDecoder::new();
        assert_eq!(decoder.feed_bytes(&[0xD0]), None);
        assert_eq!(decoder.feed_bytes(&[0x9F, 0xD1]), Some("П".to_owned()));
        assert_eq!(decoder.feed_bytes(&[0x80]), Some("р".to_owned()));
        assert!(decoder.is_empty());
    }

    #[test]
    fn test_bpe_byte_fallback_tokens() {
        // "<0xE4>", "<0xB8>", "<0xAD>" -> "中"
        let mut decoder = Utf8ByteDecoder::new();
        assert_eq!(decoder.feed_token("<0xE4>"), None);
        assert_eq!(decoder.feed_token("<0xB8>"), None);
        assert_eq!(decoder.feed_token("<0xAD>"), Some("中".to_owned()));
        assert!(decoder.is_empty());
    }

    #[test]
    fn test_prefix_text_with_split_emoji() {
        let mut decoder = Utf8ByteDecoder::new();
        assert_eq!(
            decoder.feed_bytes(b"Party: \xF0\x9F"),
            Some("Party: ".to_owned())
        );
        assert_eq!(decoder.pending_len(), 2);
        assert_eq!(
            decoder.feed_bytes(b"\x8E\x89 time!"),
            Some("🎉 time!".to_owned())
        );
        assert!(decoder.is_empty());
    }

    #[test]
    fn test_flush_incomplete_bytes() {
        let mut decoder = Utf8ByteDecoder::new();
        assert_eq!(decoder.feed_bytes(&[0xF0, 0x9F]), None);
        assert_eq!(decoder.pending_len(), 2);
        let flushed = decoder.flush();
        assert!(flushed.is_some());
        assert!(decoder.is_empty());
        assert_eq!(decoder.flush(), None);
    }
}
