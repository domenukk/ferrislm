//! Multi-family pre-tokenisation with fast byte-level ASCII run scanning (`docs/design/multimodal_tokenizer.md` §3.2).
//!
//! Splits text into the slices that byte-pair encoding or unigram segmentation is applied to.
//! Supports registered [`PreTokenizerKind`] variants:
//! - [`PreTokenizerKind::Cl100k`]: GPT-4 / Qwen2 / Qwen3 / Bailing pattern with single-digit isolation.
//! - [`PreTokenizerKind::Llama3`]: Llama-3 pattern with 1–3 digit grouping (`\p{N}{1,3}`).
//! - [`PreTokenizerKind::Gpt2`]: Classic GPT-2 pattern with optional leading space attachment.
//! - [`PreTokenizerKind::DeepSeekV3`]: DeepSeek-V3 pattern with 1–3 digit grouping.
//! - [`PreTokenizerKind::Metaspace`]: `SentencePiece` metaspace whitespace-delimited pre-tokenization.
//!
//! Every splitter strictly guarantees `concat(split(s)) == s`.

use flm_common::Result;
use flm_simd::{BLOCK_LEN, ByteClass, ascii_only, classify_and_boundaries};

pub use crate::schema::PreTokenizerKind;

/// Reference scalar (`char`-by-`char`) iterator over the pre-token slices of a string.
///
/// Retained as a `pub` oracle for differential fuzzing (`simd == scalar`) and benchmarks.
#[derive(Debug, Clone)]
pub struct ScalarPreTokens<'a> {
    /// Portion of the input that has not been split yet.
    pub(crate) rest: &'a str,
    /// Specific pre-tokenizer splitting rules.
    pub(crate) kind: PreTokenizerKind,
}

impl<'a> ScalarPreTokens<'a> {
    /// Create a new scalar reference pre-tokenizer iterator over `rest` for `kind`.
    #[inline]
    #[must_use]
    pub const fn new(rest: &'a str, kind: PreTokenizerKind) -> Self {
        Self { rest, kind }
    }
}

/// Split `text` into pre-tokens using default [`PreTokenizerKind::Cl100k`] on the scalar reference path.
#[inline]
#[must_use]
pub const fn pre_tokens_scalar(text: &str) -> ScalarPreTokens<'_> {
    ScalarPreTokens {
        rest: text,
        kind: PreTokenizerKind::Cl100k,
    }
}

impl<'a> Iterator for ScalarPreTokens<'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let len = scalar_match_len(self.rest, self.kind);
        let split_pos = if len > 0 && self.rest.is_char_boundary(len) {
            len
        } else {
            self.rest.chars().next().map_or(1, char::len_utf8)
        };
        let (head, tail) = self.rest.split_at(split_pos);
        self.rest = tail;
        Some(head)
    }
}

/// Iterator over the pre-token slices of a string accelerated by [`flm_simd::classify_and_boundaries`].
///
/// Created by [`PreTokenizerKind::pre_tokens`] or [`pre_tokens`]. Each item borrows from the original
/// input, and block classification state (`[ByteClass; BLOCK_LEN]`) lives inline on the stack so
/// iterating allocates nothing.
#[derive(Debug, Clone)]
pub struct PreTokens<'a> {
    /// Full input string slice.
    text: &'a str,
    /// Current byte offset into `text`.
    pos: usize,
    /// Specific pre-tokenizer splitting rules.
    kind: PreTokenizerKind,
    /// Index of the currently cached `BLOCK_LEN` block (`usize::MAX` prior to first block).
    block_index: usize,
    /// Whether the current `BLOCK_LEN` block is all-ASCII (`flm_simd::ascii_only`).
    block_ascii: bool,
    /// Classified byte classes for the current `BLOCK_LEN` block.
    block_classes: [ByteClass; BLOCK_LEN],
    /// Class-transition bitmask for the current `BLOCK_LEN` block.
    block_boundaries: u32,
}

impl<'a> PreTokens<'a> {
    /// Create a new SIMD-accelerated pre-tokenizer iterator over `text` for `kind`.
    #[inline]
    #[must_use]
    pub const fn new(text: &'a str, kind: PreTokenizerKind) -> Self {
        Self {
            text,
            pos: 0,
            kind,
            block_index: usize::MAX,
            block_ascii: false,
            block_classes: [ByteClass::Symbol; BLOCK_LEN],
            block_boundaries: 0,
        }
    }
}

/// Split `text` into pre-tokens using default [`PreTokenizerKind::Cl100k`].
#[inline]
#[must_use]
pub const fn pre_tokens(text: &str) -> PreTokens<'_> {
    PreTokens::new(text, PreTokenizerKind::Cl100k)
}

impl<'a> Iterator for PreTokens<'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let rest = self.text.get(self.pos..)?;
        if rest.is_empty() {
            return None;
        }
        let bytes = self.text.as_bytes();
        let cur_block_idx = self.pos >> 5;
        let block_start = cur_block_idx << 5;

        if cur_block_idx != self.block_index {
            self.block_index = cur_block_idx;
            if let Some(slice) = bytes.get(block_start..block_start + BLOCK_LEN)
                && let Ok(block) = <&[u8; BLOCK_LEN]>::try_from(slice)
                && ascii_only(block)
            {
                let prev = if block_start > 0
                    && let Some(&prev_byte) = bytes.get(block_start - 1)
                {
                    ByteClass::of(prev_byte)
                } else {
                    ByteClass::Newline
                };
                self.block_boundaries =
                    classify_and_boundaries(block, prev, &mut self.block_classes);
                self.block_ascii = true;
            } else {
                self.block_ascii = false;
            }
        }

        let len = if self.block_ascii
            && let Some(slice) = bytes.get(block_start..block_start + BLOCK_LEN)
            && let Ok(block) = <&[u8; BLOCK_LEN]>::try_from(slice)
            && let Some(simd_len) = ascii_block_match_len(
                block,
                &self.block_classes,
                self.block_boundaries,
                self.pos - block_start,
                self.kind,
            ) {
            simd_len
        } else {
            scalar_match_len(rest, self.kind)
        };

        let split_pos = if len > 0 && rest.is_char_boundary(len) {
            len
        } else {
            rest.chars().next().map_or(1, char::len_utf8)
        };
        let head = rest.get(..split_pos)?;
        self.pos += split_pos;
        Some(head)
    }
}

/// Dispatch to the scalar splitter rule for `kind`.
#[inline]
fn scalar_match_len(rest: &str, kind: PreTokenizerKind) -> usize {
    match kind {
        PreTokenizerKind::Cl100k
        | PreTokenizerKind::Qwen
        | PreTokenizerKind::Split
        | PreTokenizerKind::Sequence => match_len_bpe(rest, 1),
        PreTokenizerKind::Llama3 | PreTokenizerKind::DeepSeek | PreTokenizerKind::DeepSeekV3 => {
            match_len_bpe(rest, 3)
        }
        PreTokenizerKind::Gpt4o => match_len_case_split(rest, CaseSplitRule::O200K),
        PreTokenizerKind::Tekken => match_len_case_split(rest, CaseSplitRule::TEKKEN),
        PreTokenizerKind::Gpt2
        | PreTokenizerKind::Falcon
        | PreTokenizerKind::StarCoder
        | PreTokenizerKind::Refact
        | PreTokenizerKind::CommandR
        | PreTokenizerKind::Mpt
        | PreTokenizerKind::SmolLM
        | PreTokenizerKind::Poro
        | PreTokenizerKind::ChatGlm
        | PreTokenizerKind::Viking
        | PreTokenizerKind::Chameleon
        | PreTokenizerKind::ByteLevel => match_len_gpt2(rest),
        PreTokenizerKind::Metaspace | PreTokenizerKind::Gemma => match_len_metaspace(rest),
        PreTokenizerKind::Whitespace | PreTokenizerKind::WhitespaceSplit => {
            match_len_whitespace_pretoken(rest)
        }
        PreTokenizerKind::Bert | PreTokenizerKind::Punctuation => match_len_bert_pretoken(rest),
        PreTokenizerKind::Digits => match_len_digits_pretoken(rest),
    }
}

/// Pre-token match length for whitespace splitting.
#[inline]
fn match_len_whitespace_pretoken(rest: &str) -> usize {
    let mut chars = rest.chars();
    let Some(first) = chars.next() else {
        return 0;
    };
    let is_ws = first.is_whitespace();
    let mut len = first.len_utf8();
    for c in chars {
        if c.is_whitespace() == is_ws {
            len += c.len_utf8();
        } else {
            break;
        }
    }
    len
}

/// Pre-token match length for BERT whitespace/punctuation basic splitting.
#[inline]
fn match_len_bert_pretoken(rest: &str) -> usize {
    let mut chars = rest.chars();
    let Some(first) = chars.next() else {
        return 0;
    };
    if first.is_whitespace() {
        let mut len = first.len_utf8();
        for c in chars {
            if c.is_whitespace() {
                len += c.len_utf8();
            } else {
                break;
            }
        }
        return len;
    }
    if is_bert_punctuation_char(first) {
        return first.len_utf8();
    }
    let mut len = first.len_utf8();
    for c in chars {
        if c.is_whitespace() || is_bert_punctuation_char(c) {
            break;
        }
        len += c.len_utf8();
    }
    len
}

#[inline]
fn is_bert_punctuation_char(c: char) -> bool {
    let cp = c as u32;
    if (33..=47).contains(&cp)
        || (58..=64).contains(&cp)
        || (91..=96).contains(&cp)
        || (123..=126).contains(&cp)
    {
        return true;
    }
    matches!(
        cp,
        0x2000..=0x206F
            | 0x2E00..=0x2E7F
            | 0x3000..=0x303F
            | 0xFF01..=0xFF0F
            | 0xFF1A..=0xFF20
            | 0xFF3B..=0xFF40
            | 0xFF5B..=0xFF65
            | 0xFE30..=0xFE4F
            | 0xFE50..=0xFE6F
    )
}

/// Pre-token match length for individual digit splitting.
#[inline]
fn match_len_digits_pretoken(rest: &str) -> usize {
    let mut chars = rest.chars();
    let Some(first) = chars.next() else {
        return 0;
    };
    if first.is_ascii_digit() {
        return 1;
    }
    let mut len = first.len_utf8();
    for c in chars {
        if c.is_ascii_digit() {
            break;
        }
        len += c.len_utf8();
    }
    len
}

/// Length of the homogeneous [`ByteClass`] run starting at `lane` within the current block.
#[inline]
fn class_run_in_block(boundaries: u32, lane: usize) -> usize {
    let shifted = if lane + 1 < BLOCK_LEN {
        boundaries >> (lane + 1)
    } else {
        0
    };
    let delta = usize::try_from(shifted.trailing_zeros()).unwrap_or(BLOCK_LEN);
    (1 + delta).min(BLOCK_LEN - lane)
}

/// Advance across contiguous `Symbol` or `Quote` class runs within `classes[start..BLOCK_LEN]`.
#[inline]
fn symbol_quote_end_in_block(
    classes: &[ByteClass; BLOCK_LEN],
    boundaries: u32,
    start: usize,
) -> usize {
    let mut cur = start;
    while let Some(&class) = classes.get(cur) {
        if matches!(class, ByteClass::Symbol | ByteClass::Quote) {
            cur += class_run_in_block(boundaries, cur);
        } else {
            break;
        }
    }
    cur
}

/// How a whitespace run treats line breaks when pre-tokenizing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WhitespaceRule {
    /// `\s*[\r\n]+|\s+(?!\S)|\s+` (`cl100k_base`, `llama3`, `o200k_base`, `tekken`).
    SplitAtNewline,
    /// `\s+(?!\S)|\s+` (`gpt2`, `smollm`, `pythia`, etc.): never groups trailing newlines.
    LookaheadOnly,
}

/// Evaluate whitespace run rules on `classes[lane..BLOCK_LEN]` if the whitespace run ends before `BLOCK_LEN`.
#[inline]
fn whitespace_len_in_block(
    classes: &[ByteClass; BLOCK_LEN],
    boundaries: u32,
    lane: usize,
    rule: WhitespaceRule,
) -> Option<usize> {
    let mut cur = lane;
    let mut last_newline_end = None;
    while let Some(&class) = classes.get(cur) {
        if matches!(class, ByteClass::Space | ByteClass::Newline) {
            let run = class_run_in_block(boundaries, cur);
            cur += run;
            if rule == WhitespaceRule::SplitAtNewline && class == ByteClass::Newline {
                last_newline_end = Some(cur);
            }
        } else {
            break;
        }
    }
    if cur >= BLOCK_LEN {
        return None;
    }
    if let Some(nl_end) = last_newline_end {
        return Some(nl_end - lane);
    }
    let ws_len = cur - lane;
    Some(if ws_len > 1 { ws_len - 1 } else { 1 })
}

/// Check for an English contraction starting at `lane` (`'` followed by `s|d|m|t|ll|ve|re`).
#[inline]
fn contraction_len_in_block(block: &[u8; BLOCK_LEN], lane: usize) -> Option<Result<usize, ()>> {
    if *block.get(lane)? != b'\'' {
        return None;
    }
    if lane + 2 >= BLOCK_LEN {
        return Some(Err(()));
    }
    let b1 = block.get(lane + 1)?.to_ascii_lowercase();
    let b2 = block.get(lane + 2)?.to_ascii_lowercase();
    if matches!((b1, b2), (b'l', b'l') | (b'v' | b'r', b'e')) {
        return Some(Ok(3));
    }
    if matches!(b1, b's' | b'd' | b'm' | b't') {
        return Some(Ok(2));
    }
    None
}

/// Compute the pre-token byte length at `lane` using the precomputed `flm_simd` block classes and
/// transition bitmask when the token and its terminating lookahead lie strictly inside the block.
#[inline]
fn ascii_block_match_len(
    block: &[u8; BLOCK_LEN],
    classes: &[ByteClass; BLOCK_LEN],
    boundaries: u32,
    lane: usize,
    kind: PreTokenizerKind,
) -> Option<usize> {
    let &c0 = classes.get(lane)?;
    let &b0 = block.get(lane)?;

    match kind {
        PreTokenizerKind::Cl100k
        | PreTokenizerKind::Llama3
        | PreTokenizerKind::DeepSeek
        | PreTokenizerKind::DeepSeekV3
        | PreTokenizerKind::Qwen
        | PreTokenizerKind::Split
        | PreTokenizerKind::Sequence => {
            let max_digits = if matches!(
                kind,
                PreTokenizerKind::Cl100k
                    | PreTokenizerKind::Qwen
                    | PreTokenizerKind::Split
                    | PreTokenizerKind::Sequence
            ) {
                1
            } else {
                3
            };

            if let Some(res) = contraction_len_in_block(block, lane) {
                return match res {
                    Ok(len) => Some(len),
                    Err(err) => {
                        tracing::trace!(
                            "contraction_len_in_block boundary in Cl100k/Llama3: {err:?}"
                        );
                        None
                    }
                };
            }

            if c0 == ByteClass::Letter {
                let lrun = class_run_in_block(boundaries, lane);
                return (lane + lrun < BLOCK_LEN).then_some(lrun);
            }
            if !matches!(c0, ByteClass::Newline | ByteClass::Digit) {
                let &c1 = classes.get(lane + 1)?;
                if c1 == ByteClass::Letter {
                    let lrun = class_run_in_block(boundaries, lane + 1);
                    return (lane + 1 + lrun < BLOCK_LEN).then_some(1 + lrun);
                }
            }

            if c0 == ByteClass::Digit {
                let drun = class_run_in_block(boundaries, lane);
                if drun >= max_digits || lane + drun < BLOCK_LEN {
                    return Some(drun.min(max_digits));
                }
                return None;
            }

            let leading_space = usize::from(b0 == b' ');
            let &after_space_class = classes.get(lane + leading_space)?;
            if matches!(after_space_class, ByteClass::Symbol | ByteClass::Quote) {
                let mut end = symbol_quote_end_in_block(classes, boundaries, lane + leading_space);
                if end >= BLOCK_LEN {
                    return None;
                }
                if classes.get(end).copied() == Some(ByteClass::Newline) {
                    end += class_run_in_block(boundaries, end);
                }
                return (end < BLOCK_LEN).then_some(end - lane);
            }

            if matches!(c0, ByteClass::Space | ByteClass::Newline) {
                return whitespace_len_in_block(
                    classes,
                    boundaries,
                    lane,
                    WhitespaceRule::SplitAtNewline,
                );
            }
            None
        }
        PreTokenizerKind::Gpt2
        | PreTokenizerKind::Falcon
        | PreTokenizerKind::StarCoder
        | PreTokenizerKind::Refact
        | PreTokenizerKind::CommandR
        | PreTokenizerKind::Mpt
        | PreTokenizerKind::SmolLM
        | PreTokenizerKind::Poro
        | PreTokenizerKind::ChatGlm
        | PreTokenizerKind::Viking
        | PreTokenizerKind::Chameleon
        | PreTokenizerKind::ByteLevel => {
            if let Some(res) = contraction_len_in_block(block, lane) {
                return match res {
                    Ok(len) => Some(len),
                    Err(err) => {
                        tracing::trace!("contraction_len_in_block boundary in Gpt2: {err:?}");
                        None
                    }
                };
            }

            let leading_space = usize::from(b0 == b' ');
            let start = lane + leading_space;
            let &c_start = classes.get(start)?;
            match c_start {
                ByteClass::Letter | ByteClass::Digit => {
                    let run = class_run_in_block(boundaries, start);
                    (start + run < BLOCK_LEN).then_some(leading_space + run)
                }
                ByteClass::Symbol | ByteClass::Quote => {
                    let end = symbol_quote_end_in_block(classes, boundaries, start);
                    (end < BLOCK_LEN).then_some(end - lane)
                }
                ByteClass::Space | ByteClass::Newline | ByteClass::NonAscii => {
                    if matches!(c0, ByteClass::Space | ByteClass::Newline) {
                        whitespace_len_in_block(
                            classes,
                            boundaries,
                            lane,
                            WhitespaceRule::LookaheadOnly,
                        )
                    } else {
                        None
                    }
                }
            }
        }
        PreTokenizerKind::Metaspace | PreTokenizerKind::Gemma => {
            let want_space = matches!(c0, ByteClass::Space | ByteClass::Newline);
            let mut cur = lane;
            while let Some(&class) = classes.get(cur) {
                let is_ws = matches!(class, ByteClass::Space | ByteClass::Newline);
                if is_ws == want_space {
                    cur += class_run_in_block(boundaries, cur);
                } else {
                    break;
                }
            }
            (cur < BLOCK_LEN).then_some(cur - lane)
        }
        PreTokenizerKind::Gpt4o
        | PreTokenizerKind::Tekken
        | PreTokenizerKind::Whitespace
        | PreTokenizerKind::WhitespaceSplit
        | PreTokenizerKind::Bert
        | PreTokenizerKind::Punctuation
        | PreTokenizerKind::Digits => None,
    }
}

/// Threshold byte value below which a UTF-8 byte is single-byte ASCII (`0x00..=0x7F`).
const ASCII_LIMIT: u8 = 0x80;

/// True for the two characters the pattern treats as line breaks.
#[inline]
const fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// True for `\p{L}`.
#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

/// True for `\p{N}`.
#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

/// True for `\s`.
#[inline]
const fn is_space(c: char) -> bool {
    c.is_whitespace()
}

/// True for characters the pattern classes as symbols: neither space, letter, nor number.
#[inline]
fn is_symbol(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_number(c)
}

/// Fast ASCII-first byte length of the leading run of letters (`\p{L}`).
#[inline]
fn letter_run_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut idx = 0usize;
    while let Some(&b) = bytes.get(idx) {
        if b < ASCII_LIMIT {
            if b.is_ascii_alphabetic() {
                idx += 1;
            } else {
                return idx;
            }
        } else {
            let Some(tail) = text.get(idx..) else {
                return idx;
            };
            let extra = tail
                .char_indices()
                .find(|&(_, c)| !is_letter(c))
                .map_or(tail.len(), |(offset, _)| offset);
            return idx + extra;
        }
    }
    idx
}

/// Byte length of the leading run of characters satisfying `pred`.
#[inline]
fn run_len(text: &str, pred: impl Fn(char) -> bool) -> usize {
    text.char_indices()
        .find(|&(_, c)| !pred(c))
        .map_or(text.len(), |(offset, _)| offset)
}

/// Byte length of the pre-token starting at the front of `rest` for BPE splitters with digit bound.
#[inline]
fn match_len_bpe(rest: &str, max_digits: usize) -> usize {
    let bytes = rest.as_bytes();
    let Some(&b0) = bytes.first() else {
        return 0;
    };

    // Fast path for ASCII letters or `' '` + ASCII letter
    if b0.is_ascii_alphabetic() {
        return letter_run_len(rest);
    }
    if b0 == b' '
        && let Some(&b1) = bytes.get(1)
        && b1.is_ascii_alphabetic()
        && let Some(after_space) = rest.get(1..)
    {
        return 1 + letter_run_len(after_space);
    }

    // ASCII digits matching up to `max_digits` (1 for Cl100k, 3 for Llama-3)
    if b0.is_ascii_digit() {
        let mut len = 1;
        while len < max_digits {
            if let Some(&b) = bytes.get(len)
                && b.is_ascii_digit()
            {
                len += 1;
            } else {
                break;
            }
        }
        return len;
    }

    let Some(first) = rest.chars().next() else {
        return 0;
    };

    if let Some(len) = contraction_len(rest, first) {
        return len;
    }
    if let Some(len) = word_len(rest, first) {
        return len;
    }
    if is_number(first) {
        let mut count = 0;
        let mut len = 0;
        for c in rest.chars() {
            if is_number(c) && count < max_digits {
                count += 1;
                len += c.len_utf8();
            } else {
                break;
            }
        }
        return len;
    }
    if let Some(len) = symbol_run_len(rest, first) {
        return len;
    }
    if is_space(first) {
        return whitespace_len(rest, first, WhitespaceRule::SplitAtNewline);
    }
    first.len_utf8()
}

/// Alternative 1: an English contraction suffix such as `'ll`, `'ve`, `'s`.
#[inline]
fn contraction_len(rest: &str, first: char) -> Option<usize> {
    const QUOTE: char = '\'';
    if first != QUOTE {
        return None;
    }
    let after_quote = rest.get(QUOTE.len_utf8()..)?;
    let mut chars = after_quote.chars();
    let next = chars.next()?.to_ascii_lowercase();

    if let Some(second) = chars.next().map(|c| c.to_ascii_lowercase())
        && matches!((next, second), ('l', 'l') | ('v' | 'r', 'e'))
    {
        return Some(QUOTE.len_utf8() + next.len_utf8() + second.len_utf8());
    }
    matches!(next, 's' | 'd' | 'm' | 't').then(|| QUOTE.len_utf8() + next.len_utf8())
}

/// Alternative 2: a run of letters, optionally preceded by one non-letter, non-digit character.
#[inline]
fn word_len(rest: &str, first: char) -> Option<usize> {
    if is_letter(first) {
        return Some(letter_run_len(rest));
    }
    if is_newline(first) || is_number(first) {
        return None;
    }
    let after_first = rest.get(first.len_utf8()..)?;
    if !after_first.chars().next().is_some_and(is_letter) {
        return None;
    }
    Some(first.len_utf8() + letter_run_len(after_first))
}

/// Alternative 4: a run of symbols with an optional leading space and trailing line breaks.
#[inline]
fn symbol_run_len(rest: &str, first: char) -> Option<usize> {
    const SPACE: char = ' ';
    let leading_space = usize::from(first == SPACE) * SPACE.len_utf8();
    let after_space = rest.get(leading_space..)?;
    if !after_space.chars().next().is_some_and(is_symbol) {
        return None;
    }
    let symbols = run_len(after_space, is_symbol);
    let after_symbols = after_space.get(symbols..)?;
    Some(leading_space + symbols + run_len(after_symbols, is_newline))
}

/// Alternatives 5-7: a whitespace run, split so that a line break ends the token and a run that
/// is followed by more text leaves its final space to the next token.
#[inline]
fn whitespace_len(rest: &str, first: char, rule: WhitespaceRule) -> usize {
    let mut end = 0;
    let mut last_char_start = 0;
    let mut after_last_newline = None;
    let mut chars = 0_usize;

    for (offset, c) in rest.char_indices() {
        if !is_space(c) {
            break;
        }
        last_char_start = offset;
        end = offset + c.len_utf8();
        chars += 1;
        if rule == WhitespaceRule::SplitAtNewline && is_newline(c) {
            after_last_newline = Some(end);
        }
    }

    if let Some(newline_end) = after_last_newline {
        return newline_end;
    }
    if end == rest.len() {
        return end;
    }
    if chars > 1 {
        return last_char_start;
    }
    first.len_utf8()
}

/// GPT-2 match length: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
#[inline]
fn match_len_gpt2(rest: &str) -> usize {
    let bytes = rest.as_bytes();
    let Some(&b0) = bytes.first() else {
        return 0;
    };
    let Some(first) = rest.chars().next() else {
        return 0;
    };

    if let Some(len) = contraction_len(rest, first) {
        return len;
    }

    let has_space = b0 == b' ';
    let after_space = if has_space {
        rest.get(1..).unwrap_or("")
    } else {
        rest
    };

    if let Some(c) = after_space.chars().next() {
        let space_offset = usize::from(has_space);
        if is_letter(c) {
            return space_offset + letter_run_len(after_space);
        }
        if is_number(c) {
            let num_len = run_len(after_space, is_number);
            return space_offset + num_len;
        }
        if !is_space(c) {
            let sym_len = run_len(after_space, |ch| {
                !is_space(ch) && !is_letter(ch) && !is_number(ch)
            });
            return space_offset + sym_len;
        }
    }

    if is_space(first) {
        return whitespace_len(rest, first, WhitespaceRule::LookaheadOnly);
    }
    first.len_utf8()
}

/// What sets the case-splitting patterns (`o200k_base` and Tekken) apart from each other.
#[derive(Clone, Copy)]
struct CaseSplitRule {
    /// Most digits in one pre-token.
    max_digits: usize,
    /// Whether an English contraction such as `'ll` stays attached to its word.
    joins_contraction: bool,
}

impl CaseSplitRule {
    /// `OpenAI` `o200k_base` / `gpt-4o`.
    const O200K: Self = Self {
        max_digits: 3,
        joins_contraction: true,
    };
    /// Mistral Tekken.
    const TEKKEN: Self = Self {
        max_digits: 1,
        joins_contraction: false,
    };
}

/// Trailing slash character allowed at the end of `o200k_base` symbol runs (`[\r\n/]*`).
const O200K_SLASH_CHAR: char = '/';
/// Leading ASCII space allowed before `o200k_base` symbol runs (` ?[^\s\p{L}\p{N}]+[\r\n/]*`).
const O200K_SPACE_CHAR: char = ' ';

/// Returns `true` for Unicode combining diacritical mark blocks (`\p{M}`).
#[inline]
const fn is_unicode_mark(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

/// Returns `true` for the `o200k_base` uppercase/titlecase/modifier/other/mark letter set
/// (`[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`).
#[inline]
fn is_o200k_upper_set(c: char) -> bool {
    c.is_uppercase() || is_unicode_mark(c) || (is_letter(c) && !c.is_lowercase())
}

/// Returns `true` for the `o200k_base` lowercase/modifier/other/mark letter set
/// (`[\p{Ll}\p{Lm}\p{Lo}\p{M}]`).
#[inline]
fn is_o200k_lower_set(c: char) -> bool {
    c.is_lowercase() || is_unicode_mark(c) || (is_letter(c) && !c.is_uppercase())
}

/// Evaluates branches 1 and 2 of `o200k_base` starting at `offset` (after optional prefix char):
/// - Alt 1: `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
/// - Alt 2: `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
#[inline]
fn match_o200k_word_after_prefix(
    rest: &str,
    prefix_len: usize,
    rule: CaseSplitRule,
) -> Option<usize> {
    let body = rest.get(prefix_len..)?;
    // Alt 1 matches the longest `upper* lower+` prefix (stopping before any trailing `upper \ lower`
    // run such as `"汉字ABC"` -> `"汉字"` + `"ABC"`). Alt 2 runs only when Alt 1 cannot match.
    let mut upper_len = 0usize;
    let mut last_lower_in_upper_end = 0usize;
    for (idx, c) in body.char_indices() {
        if is_o200k_upper_set(c) {
            let end = idx + c.len_utf8();
            if is_o200k_lower_set(c) {
                last_lower_in_upper_end = end;
            }
            upper_len = end;
        } else {
            break;
        }
    }
    let after_upper = body.get(upper_len..)?;
    let mut lower_len = 0usize;
    for (idx, c) in after_upper.char_indices() {
        if is_o200k_lower_set(c) {
            lower_len = idx + c.len_utf8();
        } else {
            break;
        }
    }
    let word_len = if lower_len > 0 {
        upper_len + lower_len
    } else if last_lower_in_upper_end > 0 {
        last_lower_in_upper_end
    } else if upper_len > 0 {
        upper_len
    } else {
        return None;
    };
    let word_end = prefix_len + word_len;
    if rule.joins_contraction
        && let Some(tail) = rest.get(word_end..)
        && let Some(next) = tail.chars().next()
        && let Some(contr_len) = contraction_len(tail, next)
    {
        return Some(word_end + contr_len);
    }
    Some(word_end)
}

/// Pre-token match length for `o200k_base` and Tekken.
#[inline]
fn match_len_case_split(rest: &str, rule: CaseSplitRule) -> usize {
    let Some(first) = rest.chars().next() else {
        return 0;
    };

    // Branches 1 & 2: optional non-[\r\n\p{L}\p{N}] prefix followed by o200k word + optional contraction.
    if is_letter(first) || is_unicode_mark(first) {
        if let Some(len) = match_o200k_word_after_prefix(rest, 0, rule) {
            return len;
        }
    } else if !is_newline(first)
        && !is_number(first)
        && let Some(len) = match_o200k_word_after_prefix(rest, first.len_utf8(), rule)
    {
        return len;
    }

    // Branch 3: `\p{N}{1,max_digits}`
    if is_number(first) {
        let mut count = 0usize;
        let mut len = 0usize;
        for c in rest.chars() {
            if is_number(c) && count < rule.max_digits {
                count += 1;
                len += c.len_utf8();
            } else {
                break;
            }
        }
        return len;
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let leading_space = usize::from(first == O200K_SPACE_CHAR) * O200K_SPACE_CHAR.len_utf8();
    if let Some(after_space) = rest.get(leading_space..)
        && after_space.chars().next().is_some_and(is_symbol)
    {
        let sym_len = run_len(after_space, is_symbol);
        let tail_len = match after_space.get(sym_len..) {
            Some(tail) => run_len(tail, |c| is_newline(c) || c == O200K_SLASH_CHAR),
            None => 0,
        };
        return leading_space + sym_len + tail_len;
    }

    // Branches 5, 6, 7: `\s*[\r\n]+|\s+(?!\S)|\s+`
    if is_space(first) {
        return whitespace_len(rest, first, WhitespaceRule::SplitAtNewline);
    }

    first.len_utf8()
}

/// Metaspace whitespace/non-whitespace splitting.
#[inline]
fn match_len_metaspace(rest: &str) -> usize {
    let Some(first) = rest.chars().next() else {
        return 0;
    };
    if is_space(first) {
        run_len(rest, is_space)
    } else {
        run_len(rest, |c| !is_space(c))
    }
}

#[cfg(test)]
mod tests {
    use super::{PreTokenizerKind, pre_tokens};

    /// Collect the pre-tokens of `text` for comparison against the expected split.
    fn split(text: &str) -> Vec<&str> {
        pre_tokens(text).collect()
    }

    #[test]
    fn test_splits_words_and_leading_spaces() {
        assert_eq!(split("Hello world"), vec!["Hello", " world"]);
    }

    #[test]
    fn test_splits_contractions() {
        assert_eq!(
            split("it's I'll we've"),
            vec!["it", "'s", " I", "'ll", " we", "'ve"]
        );
    }

    #[test]
    fn test_splits_digits_individually() {
        assert_eq!(split("a123"), vec!["a", "1", "2", "3"]);
    }

    #[test]
    fn test_llama3_digit_grouping_golden() {
        let llama = PreTokenizerKind::Llama3;
        assert_eq!(llama.split("1").collect::<Vec<_>>(), vec!["1"]);
        assert_eq!(llama.split("12").collect::<Vec<_>>(), vec!["12"]);
        assert_eq!(llama.split("123").collect::<Vec<_>>(), vec!["123"]);
        assert_eq!(llama.split("1234").collect::<Vec<_>>(), vec!["123", "4"]);
        assert_eq!(llama.split("12345").collect::<Vec<_>>(), vec!["123", "45"]);
        assert_eq!(
            llama.split("123456").collect::<Vec<_>>(),
            vec!["123", "456"]
        );
        assert_eq!(
            llama.split("1234567").collect::<Vec<_>>(),
            vec!["123", "456", "7"]
        );
        assert_eq!(
            llama.split("a123b").collect::<Vec<_>>(),
            vec!["a", "123", "b"]
        );
    }

    #[test]
    fn test_keeps_newline_with_preceding_whitespace() {
        assert_eq!(split("a  \n b"), vec!["a", "  \n", " b"]);
    }

    #[test]
    fn test_trailing_whitespace_run_is_one_token() {
        assert_eq!(split("a   "), vec!["a", "   "]);
    }

    #[test]
    fn test_symbol_run_takes_leading_space_and_trailing_newlines() {
        assert_eq!(split("a ...\n\nb"), vec!["a", " ...\n\n", "b"]);
    }

    #[test]
    fn test_non_ascii_letters_stay_together() {
        assert_eq!(split("Grüße 日本語"), vec!["Grüße", " 日本語"]);
    }

    #[test]
    fn test_every_input_is_consumed_exactly_once() {
        for text in ["", " ", "\n\n\n", "a", "🦀🦀", "  x\t\ty  ", "'''", "a'b"] {
            assert_eq!(split(text).concat(), text, "round trip failed for {text:?}");
        }
    }

    #[test]
    fn test_gpt2_whitespace_matches_lookahead_only_on_scalar_and_simd() {
        let cases: &[(&str, &[&str])] = &[
            (
                "center\">\n\n<img",
                &["center", "\">", "\n", "\n", "<", "img"],
            ),
            (
                "MIT)\n\n[Website",
                &["MIT", ")", "\n", "\n", "[", "Website"],
            ),
            ("a   ", &["a", "   "]),
            ("a  \n b", &["a", "  \n", " b"]),
            ("a\n\n\nb", &["a", "\n\n", "\n", "b"]),
            ("\n\n\n", &["\n\n\n"]),
        ];
        let pad = " padding_to_exceed_32_byte_simd_block";
        for kind in [PreTokenizerKind::Gpt2, PreTokenizerKind::SmolLM] {
            for &(input, expected) in cases {
                let scalar: Vec<&str> = kind.pre_tokens_scalar(input).collect();
                let simd: Vec<&str> = kind.pre_tokens(input).collect();
                assert_eq!(scalar, expected, "{kind:?} scalar mismatch for {input:?}");
                assert_eq!(simd, expected, "{kind:?} simd mismatch for {input:?}");
                let long = format!("{input}{pad}");
                assert_eq!(
                    kind.pre_tokens(&long).collect::<Vec<_>>(),
                    kind.pre_tokens_scalar(&long).collect::<Vec<_>>(),
                    "{kind:?} simd vs scalar mismatch on long input {long:?}"
                );
            }
        }
    }

    #[test]
    fn test_split_and_sequence_match_scalar_in_simd_block() {
        let sample = "alpha 1234 ...\n\nbeta 56789 gamma delta epsilon";
        for kind in [PreTokenizerKind::Split, PreTokenizerKind::Sequence] {
            assert_eq!(
                kind.pre_tokens(sample).collect::<Vec<_>>(),
                kind.pre_tokens_scalar(sample).collect::<Vec<_>>(),
                "{kind:?} simd vs scalar mismatch"
            );
        }
    }

    #[test]
    fn test_gemma4_space_split_pre_tokenizer_and_on_disk_checkpoint() {
        assert_eq!(
            PreTokenizerKind::from_regex(" ").expect("ASCII space split must resolve to Metaspace"),
            PreTokenizerKind::Metaspace
        );
        assert_eq!(
            PreTokenizerKind::from_regex("\u{2581}")
                .expect("Metaspace char must resolve to Metaspace"),
            PreTokenizerKind::Metaspace
        );

        let gemma4_dir = std::path::Path::new("../../models/gemma-4-e4b");
        if gemma4_dir.join("tokenizer.json").exists() {
            let tok = crate::BpeTokenizer::from_directory(gemma4_dir)
                .expect("BpeTokenizer::from_directory should load models/gemma-4-e4b");
            let ids =
                crate::Tokenizer::encode(&tok, "2 + 2 = 4", false).expect("encode Gemma 4 prompt");
            assert!(
                !ids.is_empty(),
                "encoded Gemma 4 tokens should not be empty"
            );
            let decoded =
                crate::Tokenizer::decode(&tok, &ids, false).expect("decode Gemma 4 tokens");
            assert!(
                decoded.contains('2') && decoded.contains('4'),
                "decoded text mismatch: {decoded:?}"
            );
        }
    }
}
