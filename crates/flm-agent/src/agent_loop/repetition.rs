#![forbid(unsafe_code)]
//! Degenerate text repetition detector for streamed generations (`L164.B.2`).
//!
//! A decoding loop (`"the the the …"`, a paragraph emitted over and over) burns the whole token
//! budget before any tool-call loop check can run. [`TextRepetitionDetector`] watches the streamed
//! bytes and reports as soon as the tail of the stream consists of at least
//! [`MIN_REPETITION_COUNT`] back-to-back copies of one unit of up to [`MAX_REPETITION_PERIOD_BYTES`]
//! bytes, spanning at least [`MIN_REPETITION_SPAN_BYTES`].
//!
//! For every period `p` it tracks the length of the current run of positions where
//! `byte[i] == byte[i - p]`; a run of `p * (MIN_REPETITION_COUNT - 1)` means the last
//! `p * MIN_REPETITION_COUNT` bytes repeat a `p`-byte unit. State is two fixed-size arrays, so
//! [`TextRepetitionDetector::push`] performs zero heap allocations.

/// Longest repeating unit, in bytes, the detector recognises.
pub const MAX_REPETITION_PERIOD_BYTES: usize = 256;

/// Minimum number of back-to-back copies of a unit that counts as degenerate repetition.
pub const MIN_REPETITION_COUNT: usize = 3;

/// Alias for [`MIN_REPETITION_COUNT`] expressing the minimum consecutive repeated copies threshold.
pub const MIN_REPETITION_COPIES: usize = MIN_REPETITION_COUNT;

/// Minimum total length, in bytes, of the repeated tail before it is reported.
pub const MIN_REPETITION_SPAN_BYTES: usize = 256;

/// Rolling window of whitespace/punctuation-delimited words inspected for degenerate token-salad loops (`L170.A.1`).
pub const WORD_REPETITION_WINDOW: usize = 32;

/// Maximum distinct words in [`WORD_REPETITION_WINDOW`] words before the stream is flagged as degenerate (`L170.A.1`).
pub const MAX_DEGENERATE_UNIQUE_WORDS: usize = 4;

/// Minimum occurrences of a single word inside [`WORD_REPETITION_WINDOW`] words that counts as degenerate (`L170.A.1`).
pub const MIN_DOMINANT_WORD_COUNT: usize = 12;

/// Maximum distinct alphabetic words allowed alongside [`MIN_DOMINANT_WORD_COUNT`] (`L170.A.1`).
///
/// Varied code or markup often repeats a single keyword (`self`, `var`, `td`) 12+ times alongside
/// many distinct identifiers (`unique_count > 8`), which must not trip prose word-salad detection.
pub const MAX_DOMINANT_WORD_UNIQUE_WORDS: usize = 8;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;
const JSON_UNICODE_ESCAPE_HEX_DIGITS: u8 = 4;

/// Diagnostic describing a detected degenerate repetition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextRepetition {
    /// Length in bytes of the repeating unit.
    pub period_bytes: usize,
    /// Number of complete back-to-back copies of the unit at the tail of the stream.
    pub copies: usize,
}

/// Streaming detector for degenerate periodic and low-entropy word repetition in generated text.
#[derive(Debug, Clone)]
pub struct TextRepetitionDetector {
    window: [u8; MAX_REPETITION_PERIOD_BYTES],
    runs: [usize; MAX_REPETITION_PERIOD_BYTES],
    seen: usize,
    word_hashes: [u64; WORD_REPETITION_WINDOW],
    word_lens: [usize; WORD_REPETITION_WINDOW],
    words_seen: usize,
    cur_word_hash: u64,
    cur_word_len: usize,
    cur_word_has_alpha: bool,
    in_escape: bool,
    unicode_escape_remaining: u8,
}

impl Default for TextRepetitionDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl TextRepetitionDetector {
    /// Creates an empty detector.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            window: [0; MAX_REPETITION_PERIOD_BYTES],
            runs: [0; MAX_REPETITION_PERIOD_BYTES],
            seen: 0,
            word_hashes: [0; WORD_REPETITION_WINDOW],
            word_lens: [0; WORD_REPETITION_WINDOW],
            words_seen: 0,
            cur_word_hash: FNV_OFFSET_BASIS,
            cur_word_len: 0,
            cur_word_has_alpha: false,
            in_escape: false,
            unicode_escape_remaining: 0,
        }
    }

    /// Feeds the next streamed chunk; returns the first repetition found at any byte of the chunk.
    pub fn push(&mut self, chunk: &str) -> Option<TextRepetition> {
        self.push_inner(chunk, true)
    }

    /// Feeds structured payload bytes (such as serialized tool-call arguments containing JSON,
    /// HTML, CSS, or SVG) through the exact byte-period detector only, skipping the prose
    /// word-salad heuristic that false-triggers on repeated record keys or SVG path commands.
    pub fn push_periodic_only(&mut self, chunk: &str) -> Option<TextRepetition> {
        self.push_inner(chunk, false)
    }

    /// Feeds prose text extracted from a mixed chunk through the word-salad heuristic only,
    /// without double-counting bytes already passed to [`Self::push_periodic_only`].
    pub fn push_words_only(&mut self, prose: &str) -> Option<TextRepetition> {
        let mut found = None;
        for &byte in prose.as_bytes() {
            let hit = self.push_word_byte(byte);
            if found.is_none() {
                found = hit;
            }
        }
        found
    }

    /// Clears the rolling prose word-salad window while preserving the byte-period ring buffer.
    ///
    /// Call at structured tool-call boundaries so tool JSON never bleeds into surrounding prose.
    pub const fn reset_word_window(&mut self) {
        self.words_seen = 0;
        self.cur_word_hash = FNV_OFFSET_BASIS;
        self.cur_word_len = 0;
        self.cur_word_has_alpha = false;
        self.in_escape = false;
        self.unicode_escape_remaining = 0;
    }

    fn push_inner(&mut self, chunk: &str, check_words: bool) -> Option<TextRepetition> {
        let mut found = None;
        for &byte in chunk.as_bytes() {
            let hit = self.push_byte(byte, check_words);
            if found.is_none() {
                found = hit;
            }
        }
        found
    }

    fn push_byte(&mut self, byte: u8, check_words: bool) -> Option<TextRepetition> {
        let mut found = None;
        let max_period = self.seen.min(MAX_REPETITION_PERIOD_BYTES);
        for (offset, run) in self.runs.iter_mut().enumerate().take(max_period) {
            let period = offset.saturating_add(1);
            let earlier_slot = self.seen.wrapping_sub(period) % MAX_REPETITION_PERIOD_BYTES;
            let matches = self.window.get(earlier_slot) == Some(&byte);
            *run = if matches { run.saturating_add(1) } else { 0 };
            let copies = run.div_euclid(period).saturating_add(1);
            let span = copies.saturating_mul(period);
            if found.is_none()
                && copies >= MIN_REPETITION_COUNT
                && span >= MIN_REPETITION_SPAN_BYTES
            {
                found = Some(TextRepetition {
                    period_bytes: period,
                    copies,
                });
            }
        }
        if let Some(slot) = self.window.get_mut(self.seen % MAX_REPETITION_PERIOD_BYTES) {
            *slot = byte;
        }
        self.seen = self.seen.saturating_add(1);
        if check_words
            && let Some(word_rep) = self.push_word_byte(byte)
            && found.is_none()
        {
            found = Some(word_rep);
        }
        found
    }

    fn push_word_byte(&mut self, byte: u8) -> Option<TextRepetition> {
        if self.unicode_escape_remaining > 0 {
            if byte.is_ascii_hexdigit() {
                self.unicode_escape_remaining = self.unicode_escape_remaining.saturating_sub(1);
                return None;
            }
            self.unicode_escape_remaining = 0;
        }
        if self.in_escape {
            self.in_escape = false;
            if matches!(
                byte,
                b'n' | b'r' | b't' | b'b' | b'f' | b'\\' | b'"' | b'/' | b'\''
            ) {
                return None;
            }
            if byte == b'u' {
                self.unicode_escape_remaining = JSON_UNICODE_ESCAPE_HEX_DIGITS;
                return None;
            }
        }
        if byte == b'\\' {
            self.in_escape = true;
            return self.flush_current_word();
        }
        if byte.is_ascii_alphanumeric() {
            let lower = byte.to_ascii_lowercase();
            self.cur_word_hash = (self.cur_word_hash ^ u64::from(lower)).wrapping_mul(FNV_PRIME);
            self.cur_word_len = self.cur_word_len.saturating_add(1);
            self.cur_word_has_alpha |= lower.is_ascii_alphabetic();
            return None;
        }
        self.flush_current_word()
    }

    fn flush_current_word(&mut self) -> Option<TextRepetition> {
        if self.cur_word_len == 0 {
            return None;
        }
        if !self.cur_word_has_alpha {
            self.cur_word_hash = FNV_OFFSET_BASIS;
            self.cur_word_len = 0;
            return None;
        }
        let slot = self.words_seen % WORD_REPETITION_WINDOW;
        if let Some(slot_hash) = self.word_hashes.get_mut(slot) {
            *slot_hash = self.cur_word_hash;
        }
        if let Some(slot_len) = self.word_lens.get_mut(slot) {
            *slot_len = self.cur_word_len;
        }
        self.words_seen = self.words_seen.saturating_add(1);
        self.cur_word_hash = FNV_OFFSET_BASIS;
        self.cur_word_len = 0;
        self.cur_word_has_alpha = false;
        if self.words_seen < WORD_REPETITION_WINDOW {
            return None;
        }
        let mut unique_count = 0usize;
        let mut max_freq = 0usize;
        let mut dominant_len = 1usize;
        for (i, (&h, &w_len)) in self
            .word_hashes
            .iter()
            .zip(self.word_lens.iter())
            .enumerate()
        {
            let seen_before = self.word_hashes.iter().take(i).any(|&prev| prev == h);
            if !seen_before {
                unique_count = unique_count.saturating_add(1);
                let tail_matches = self
                    .word_hashes
                    .iter()
                    .skip(i.saturating_add(1))
                    .filter(|&&later| later == h)
                    .count();
                let freq = 1usize.saturating_add(tail_matches);
                if freq > max_freq {
                    max_freq = freq;
                    dominant_len = w_len.saturating_add(1);
                }
            }
        }
        let is_low_vocab_loop = unique_count <= MAX_DEGENERATE_UNIQUE_WORDS;
        let is_dominant_word_salad =
            max_freq >= MIN_DOMINANT_WORD_COUNT && unique_count <= MAX_DOMINANT_WORD_UNIQUE_WORDS;
        if is_low_vocab_loop || is_dominant_word_salad {
            return Some(TextRepetition {
                period_bytes: dominant_len,
                copies: max_freq,
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use fast_rands::{Rand, RomuDuoJrRand};

    use super::*;

    const SEED: u64 = 0x0005_eed1_640b;
    const PROSE_ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz .,\n";
    const PROSE_LEN: usize = 16 * 1024;

    fn seeded_prose(len: usize) -> String {
        let mut rng = RomuDuoJrRand::with_seed(SEED);
        std::iter::repeat_with(|| {
            let byte = rng
                .choose(PROSE_ALPHABET.iter().copied())
                .expect("non-empty prose alphabet");
            char::from(byte)
        })
        .take(len)
        .collect()
    }

    #[test]
    fn varied_prose_never_triggers() {
        let mut detector = TextRepetitionDetector::new();
        assert_eq!(detector.push(&seeded_prose(PROSE_LEN)), None);
    }

    #[test]
    fn repeated_sentence_triggers_with_its_period() {
        let unit = "I will now call the tool again. ";
        let mut detector = TextRepetitionDetector::new();
        assert_eq!(detector.push(&seeded_prose(PROSE_LEN.div_euclid(4))), None);
        let mut hit = None;
        for _ in 0..(MIN_REPETITION_SPAN_BYTES.div_euclid(unit.len()) + MIN_REPETITION_COUNT) {
            if let Some(found) = detector.push(unit) {
                hit = Some(found);
                break;
            }
        }
        let found = hit.expect("repeated sentence must be detected");
        assert_eq!(found.period_bytes, unit.len());
        assert!(found.copies >= MIN_REPETITION_COUNT);
        assert!(found.copies * found.period_bytes >= MIN_REPETITION_SPAN_BYTES);
    }

    #[test]
    fn short_repetition_below_span_is_tolerated() {
        let mut detector = TextRepetitionDetector::new();
        let separator = "-".repeat(MIN_REPETITION_SPAN_BYTES - 1);
        assert_eq!(detector.push(&separator), None);
        assert!(detector.push("-").is_some(), "span threshold reached");
    }

    #[test]
    fn medium_paragraph_period_above_128_bytes_triggers() {
        let unit = "The assistant is repeating a medium-length explanation about banana plants and herbaceous stems in a self-talking loop without stopping. ";
        assert!(
            unit.len() > 128 && unit.len() <= MAX_REPETITION_PERIOD_BYTES,
            "unit length ({}) must lie in (128, {}]",
            unit.len(),
            MAX_REPETITION_PERIOD_BYTES
        );
        let mut detector = TextRepetitionDetector::new();
        let mut hit = None;
        for _ in 0..=MIN_REPETITION_COUNT {
            if let Some(found) = detector.push(unit) {
                hit = Some(found);
                break;
            }
        }
        let found = hit.expect("repeated >128-byte sentence must be detected");
        assert_eq!(found.period_bytes, unit.len());
        assert_eq!(found.copies, MIN_REPETITION_COPIES);
    }

    #[test]
    fn non_periodic_degenerate_word_salad_triggers() {
        let salad = "I at time. time time in time at time in the time at time in time. \
                     time in the time at time in time at the time in time at time in time ";
        let mut detector = TextRepetitionDetector::new();
        let found = detector
            .push(salad)
            .expect("non-periodic degenerate word salad must trigger");
        assert!(found.copies >= MIN_DOMINANT_WORD_COUNT);
    }

    #[test]
    fn json_escaped_multiline_tool_call_does_not_false_trigger() {
        let payload = concat!(
            r#"<tool_call>{"name":"file_write","arguments":{"path":"styles.css","content":"#,
            r#"body {\n\tdisplay: grid;\n\tgap: 12px;\n\tcolor: #112233;\n\tbackground: #fafafa;\n}\n"#,
            r#".card {\n\tpadding: 16px;\n\tmargin: 8px;\n\tborder: 1px solid #ddd;\n\tborder-radius: 6px;\n}\n"#,
            r#".header {\n\tfont-weight: 700;\n\tletter-spacing: 0.02em;\n\tline-height: 1.4;\n}\n"#,
            r#".footer {\n\topacity: 0.8;\n\tfont-size: 13px;\n\tcontent: \"\u003cspan\u003eok\";\n}\r\n"#,
            r#"}}</tool_call>"#,
        );
        let mut whole = TextRepetitionDetector::new();
        assert_eq!(whole.push(payload), None);

        // Byte-by-byte streaming splits every `\` from `n`/`t`/`uXXXX`.
        let mut split = TextRepetitionDetector::new();
        for ch in payload.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            assert_eq!(split.push(s), None, "chunk-split escape must not trigger");
        }
    }

    #[test]
    fn escaped_backslash_followed_by_letter_counts_letter_as_word() {
        use std::fmt::Write as _;
        let mut repeated = String::new();
        for i in 0..WORD_REPETITION_WINDOW {
            if i % 2 == 0 {
                repeated.push_str(r"\\n ");
            } else {
                let bucket = i.div_euclid(2) % 4;
                write!(repeated, "tok{bucket} ").expect("write to String");
            }
        }
        let mut detector = TextRepetitionDetector::new();
        let found = detector
            .push(&repeated)
            .expect("escaped backslash ends escape so repeated literal 'n' counts as a word");
        assert!(found.copies >= MIN_DOMINANT_WORD_COUNT);
    }

    #[test]
    fn numeric_arrays_and_css_rgba_do_not_false_trigger() {
        let payload = "solar = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.8, 1.9, 3.2, 4.4, 5.1, \
                       5.6, 5.4, 4.8, 3.7, 2.3, 1.1, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]\n\
                       box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.08), 0 4px 12px rgba(0, 0, 0, 0.12);";
        let mut detector = TextRepetitionDetector::new();
        assert_eq!(detector.push(payload), None);
    }

    #[test]
    fn high_diversity_code_with_repeated_keyword_does_not_false_trigger() {
        use std::fmt::Write as _;
        let mut code = String::new();
        for i in 0..WORD_REPETITION_WINDOW {
            writeln!(code, "self.metric_alpha_{i} = var(--token-beta-{i});")
                .expect("write to String");
        }
        let mut detector = TextRepetitionDetector::new();
        assert_eq!(detector.push(&code), None);
    }

    #[test]
    fn structured_svg_and_json_tool_payload_only_checks_byte_period() {
        use std::fmt::Write as _;
        let mut svg_and_json = String::from(r#"<svg viewBox="0 0 240 100"><path d="M 0 100"#);
        for hour in 1..24 {
            let y = 100 - (hour * 3) % 70;
            write!(svg_and_json, " L {} {y}", hour * 10).expect("write to String");
        }
        svg_and_json.push_str(r#"" />"#);
        for hour in 0..12 {
            write!(
                svg_and_json,
                r#"<circle cx="{}" cy="{}" r="3" />"#,
                hour * 20,
                20 + hour * 5
            )
            .expect("write to String");
        }
        svg_and_json.push_str("</svg>");
        let mut detector = TextRepetitionDetector::new();
        assert_eq!(detector.push_periodic_only(&svg_and_json), None);

        let degenerate = "repeated_tool_arg_line ".repeat(20);
        assert!(
            detector.push_periodic_only(&degenerate).is_some(),
            "exact byte-period loop inside tool call must still trigger"
        );
    }

    #[test]
    fn reset_word_window_isolates_tool_payload_from_trailing_prose() {
        let mut detector = TextRepetitionDetector::new();
        assert_eq!(
            detector.push_periodic_only(
                r#"<tool_call>{"name":"file_write","arguments":{}}</tool_call>"#
            ),
            None
        );
        detector.reset_word_window();
        let salad = "wait maybe wait let wait maybe wait wait let maybe wait wait \
                     wait maybe let wait wait maybe wait let wait maybe wait wait \
                     let wait maybe wait wait wait maybe wait let wait wait maybe ";
        assert!(
            detector.push_words_only(salad).is_some(),
            "trailing word salad after tool call must still trigger"
        );
    }

    #[test]
    fn truly_degenerate_escaped_newline_loop_still_triggers_via_byte_period() {
        let mut detector = TextRepetitionDetector::new();
        let loop_text = r"\n".repeat(MIN_REPETITION_SPAN_BYTES);
        assert!(
            detector.push(&loop_text).is_some(),
            "byte-period detector must still catch degenerate \\n loops"
        );
    }
}
