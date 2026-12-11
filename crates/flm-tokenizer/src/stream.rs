//! Incremental zero-allocation UTF-8 decoder for streaming token generation.

/// Maximum length of an incomplete UTF-8 scalar prefix (`1..=3` bytes).
const MAX_INCOMPLETE_BYTES: usize = 3;
/// Capacity of the stack scratch buffer combining `tail` (`<= 3` bytes) + incoming bytes (`<= 4` bytes).
const COMBINED_BUF_CAP: usize = 7;

/// Safely convert a buffer length into a `tail_len` byte count without panicking.
#[inline]
fn to_tail_len(len: usize) -> u8 {
    match u8::try_from(len).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    }
}

/// Streaming decoder that accumulates raw token bytes on the stack and emits complete, valid UTF-8 chunks.
///
/// Uses a fixed 3-byte stack buffer (`tail`) rather than a heap `Vec<u8>`, so [`Self::push_into`]
/// and [`Self::finish_into`] perform **zero heap allocations** once the caller's output `String`
/// has sufficient capacity.
#[derive(Debug, Default, Clone, Copy)]
pub struct Utf8StreamDecoder {
    /// Incomplete trailing UTF-8 prefix bytes (`0..=3` bytes) awaiting completion.
    tail: [u8; MAX_INCOMPLETE_BYTES],
    /// Number of valid bytes currently stored in `tail` (`0..=3`).
    tail_len: u8,
}

impl Utf8StreamDecoder {
    /// Create a new empty streaming decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tail: [0u8; MAX_INCOMPLETE_BYTES],
            tail_len: 0,
        }
    }

    /// Append newly received raw bytes into `out` without allocating intermediate strings.
    ///
    /// Any incomplete multi-byte UTF-8 sequence at the end of `new_bytes` is held in the internal
    /// 3-byte stack register until the next call or [`Self::finish_into`].
    pub fn push_into(&mut self, mut new_bytes: &[u8], out: &mut String) {
        while self.tail_len > 0 && !new_bytes.is_empty() {
            let t_len = usize::from(self.tail_len);
            let take = new_bytes.len().min(COMBINED_BUF_CAP.saturating_sub(t_len));
            let mut combined = [0u8; COMBINED_BUF_CAP];
            if let Some(dst) = combined.get_mut(..t_len)
                && let Some(src) = self.tail.get(..t_len)
            {
                dst.copy_from_slice(src);
            }
            if let Some(dst) = combined.get_mut(t_len..t_len + take)
                && let Some(src) = new_bytes.get(..take)
            {
                dst.copy_from_slice(src);
            }
            let Some(combined_slice) = combined.get(..t_len + take) else {
                break;
            };

            match std::str::from_utf8(combined_slice) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.tail_len = 0;
                    new_bytes = new_bytes.get(take..).unwrap_or(&[]);
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Some(valid_bytes) = combined_slice.get(..valid_up_to)
                            && let Ok(valid_str) = std::str::from_utf8(valid_bytes)
                        {
                            out.push_str(valid_str);
                        }
                        let consumed_from_new = valid_up_to.saturating_sub(t_len);
                        self.tail_len = 0;
                        new_bytes = new_bytes.get(consumed_from_new..).unwrap_or(&[]);
                    } else if let Some(err_len) = err.error_len() {
                        out.push(char::REPLACEMENT_CHARACTER);
                        if err_len < t_len {
                            self.tail.copy_within(err_len..t_len, 0);
                            self.tail_len = to_tail_len(t_len - err_len);
                        } else {
                            let consumed_from_new = err_len - t_len;
                            self.tail_len = 0;
                            new_bytes = new_bytes.get(consumed_from_new..).unwrap_or(&[]);
                        }
                    } else {
                        // Still incomplete even with all of `new_bytes` (`take == new_bytes.len`).
                        let total = t_len + take;
                        if let Some(dst) = self.tail.get_mut(..total)
                            && let Some(src) = combined_slice.get(..total)
                        {
                            dst.copy_from_slice(src);
                            self.tail_len = to_tail_len(total);
                        }
                        return;
                    }
                }
            }
        }

        while !new_bytes.is_empty() {
            match std::str::from_utf8(new_bytes) {
                Ok(valid) => {
                    out.push_str(valid);
                    return;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Some(valid_bytes) = new_bytes.get(..valid_up_to)
                            && let Ok(valid_str) = std::str::from_utf8(valid_bytes)
                        {
                            out.push_str(valid_str);
                        }
                        let Some(rest) = new_bytes.get(valid_up_to..) else {
                            return;
                        };
                        new_bytes = rest;
                    }
                    if let Some(err_len) = err.error_len() {
                        out.push(char::REPLACEMENT_CHARACTER);
                        let Some(rest) = new_bytes.get(err_len..) else {
                            return;
                        };
                        new_bytes = rest;
                    } else {
                        let rem = new_bytes.len().min(MAX_INCOMPLETE_BYTES);
                        if let Some(dst) = self.tail.get_mut(..rem)
                            && let Some(src) = new_bytes.get(..rem)
                        {
                            dst.copy_from_slice(src);
                            self.tail_len = to_tail_len(rem);
                        }
                        return;
                    }
                }
            }
        }
    }

    /// Flush any remaining incomplete buffered bytes into `out` as replacement characters (`\u{FFFD}`)
    /// without allocating.
    pub fn finish_into(&mut self, out: &mut String) {
        while self.tail_len > 0 {
            let t_len = usize::from(self.tail_len);
            let Some(slice) = self.tail.get(..t_len) else {
                self.tail_len = 0;
                break;
            };
            match std::str::from_utf8(slice) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.tail_len = 0;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0
                        && let Some(valid_bytes) = slice.get(..valid_up_to)
                        && let Ok(valid_str) = std::str::from_utf8(valid_bytes)
                    {
                        out.push_str(valid_str);
                    }
                    out.push(char::REPLACEMENT_CHARACTER);
                    let step =
                        valid_up_to.saturating_add(err.error_len().unwrap_or(t_len - valid_up_to));
                    if step < t_len {
                        self.tail.copy_within(step..t_len, 0);
                        self.tail_len = to_tail_len(t_len - step);
                    } else {
                        self.tail_len = 0;
                    }
                }
            }
        }
    }

    /// Append newly received raw bytes and return any newly complete, valid UTF-8 string chunk.
    #[must_use]
    pub fn push_bytes(&mut self, new_bytes: &[u8]) -> String {
        let mut out = String::new();
        self.push_into(new_bytes, &mut out);
        out
    }

    /// Flush any remaining buffered bytes as lossy UTF-8 on end-of-stream.
    #[must_use]
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        self.finish_into(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::Utf8StreamDecoder;

    #[test]
    fn test_stream_ascii_chunks() {
        let mut decoder = Utf8StreamDecoder::new();
        assert_eq!(decoder.push_bytes(b"hello "), "hello ");
        assert_eq!(decoder.push_bytes(b"world"), "world");
        assert_eq!(decoder.finish(), "");
    }

    #[test]
    fn test_stream_split_emoji() {
        let emoji_bytes = "🤙".as_bytes();
        assert_eq!(emoji_bytes.len(), 4);

        let mut decoder = Utf8StreamDecoder::new();
        let chunk1 = decoder.push_bytes(&emoji_bytes[..2]);
        assert_eq!(chunk1, "");

        let chunk2 = decoder.push_bytes(&emoji_bytes[2..]);
        assert_eq!(chunk2, "🤙");
        assert_eq!(decoder.finish(), "");
    }

    #[test]
    fn test_stream_split_cjk() {
        let cjk_bytes = "你好".as_bytes();

        let mut decoder = Utf8StreamDecoder::new();
        assert_eq!(decoder.push_bytes(&cjk_bytes[..2]), "");
        assert_eq!(decoder.push_bytes(&cjk_bytes[2..4]), "你");
        assert_eq!(decoder.push_bytes(&cjk_bytes[4..]), "好");
        assert_eq!(decoder.finish(), "");
    }
}
