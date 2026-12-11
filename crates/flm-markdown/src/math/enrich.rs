//! Unified Markdown AST math & ASCII-art shielding and promotion on [`MdDocument`].
//!
//! Shields inline and display LaTeX expressions (`$...$`, `$$...$$`, `\(...\)`, `\[...\]`) before
//! `CommonMark` parsing so backslashes (`\(`, `\[`, `\\`), underscores (`_`), and asterisks (`*`)
//! inside equations are never mangled by `CommonMark` emphasis or escape rules, and restores them
//! directly into [`MdBlock::Math`] and [`MdInline::Math`] nodes with pre-parsed [`MathNode`] ASTs.

use std::borrow::Cow;

use super::{MathNode, parse_latex};
use crate::{
    ascii_art::extract_plain_multiline_text,
    ast::{CodeLanguage, HighlightedLine, MdBlock, MdDocument, MdInline},
    parse::parse,
};

const SHIELD_PREFIX: &str = "\u{e000}FLMMATH";
const SHIELD_SUFFIX: char = '\u{e001}';
const DISPLAY_DOLLAR_DELIM: &str = "$$";
const INLINE_DOLLAR_CHAR: char = '$';
const DISPLAY_BRACKET_OPEN: &str = r"\[";
const DISPLAY_BRACKET_CLOSE: &str = r"\]";
const INLINE_PAREN_OPEN: &str = r"\(";
const INLINE_PAREN_CLOSE: &str = r"\)";
const BACKTICK_FENCE: &str = "```";
const TILDE_FENCE: &str = "~~~";
const CONTAINER_PREFIX_CHARS: &[char] = &[' ', '\t', '>'];
const MIN_FENCE_RUN: usize = 3;
const SINGLE_LINE_FENCE_MIN_LEN: usize = 6;
const FENCE_REWRITE_PADDING: usize = 4;
const SHIELD_BUFFER_PADDING: usize = 16;
const MATH_LANG_LATEX: &str = "latex";
const MATH_LANG_MATH: &str = "math";
const MATH_LANG_TEX: &str = "tex";
const LINK_REF_CLOSE_COLON: &str = "]:";
const LINK_REF_OPEN_CHAR: char = '[';
const LINK_REF_CLOSE_CHAR: char = ']';
const BACKTICK_CHAR: char = '`';
const TILDE_CHAR: char = '~';
const EMPTY_COMMITTED_SOURCE: &str = "";
const MAX_CACHED_STREAM_INPUT_BYTES: usize = 512 * 1024;
const STREAMING_CACHE_CAPACITY: usize = 4;

/// Type alias preserving backwards compatibility with [`MdDocument`].
pub type EnrichedDocument = MdDocument;
/// Type alias preserving backwards compatibility with [`MdInline`].
pub type EnrichedInline = MdInline;

/// A segment produced by splitting inline math from plain text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InlineMathSegment {
    /// Literal non-math text.
    Text(String),
    /// Extracted inline or display math expression.
    Math {
        /// Raw LaTeX source inside the delimiters.
        latex: String,
        /// `true` for `$$...$$` and `\[...\]`, `false` for `$...$` and `\(...\)`.
        display: bool,
    },
}

/// Shielded mathematical expression extracted during the pre-`CommonMark` pass.
#[derive(Debug, Clone)]
pub(crate) struct ShieldedMath {
    pub(crate) raw: String,
    pub(crate) latex: String,
    pub(crate) display: bool,
}

fn contains_any_math_marker(text: &str) -> bool {
    text.contains(INLINE_DOLLAR_CHAR)
        || text.contains(INLINE_PAREN_OPEN)
        || text.contains(DISPLAY_BRACKET_OPEN)
}

/// Splits `text` into [`InlineMathSegment`] runs, applying the currency guard so `$5 to $10`
/// is preserved as literal text.
#[must_use]
pub fn split_inline_math(text: &str) -> Vec<InlineMathSegment> {
    if text.is_empty() || !contains_any_math_marker(text) {
        return vec![InlineMathSegment::Text(text.to_owned())];
    }

    let mut out = Vec::new();
    let mut last_end = 0usize;
    let mut i = 0usize;
    let bytes = text.as_bytes();

    while i < bytes.len() {
        if let Some((match_end, latex, display)) = try_match_math_at(text, i) {
            if i > last_end
                && let Some(slice) = text.get(last_end..i)
            {
                out.push(InlineMathSegment::Text(slice.to_owned()));
            }
            out.push(InlineMathSegment::Math { latex, display });
            i = match_end;
            last_end = match_end;
        } else {
            let step = text
                .get(i..)
                .and_then(|s| s.chars().next())
                .map_or(1, char::len_utf8);
            i += step;
        }
    }

    if last_end < text.len()
        && let Some(slice) = text.get(last_end..)
    {
        out.push(InlineMathSegment::Text(slice.to_owned()));
    }
    if out.is_empty() {
        out.push(InlineMathSegment::Text(text.to_owned()));
    }
    out
}

fn contains_blank_line_or_fence(slice: &str) -> bool {
    let mut iter = slice.split('\n').peekable();
    let mut is_first = true;
    while let Some(line) = iter.next() {
        let is_last = iter.peek().is_none();
        if !is_first && !is_last && line.trim().is_empty() {
            return true;
        }
        let body = line.trim_start_matches(CONTAINER_PREFIX_CHARS);
        if body.starts_with(BACKTICK_FENCE) || body.starts_with(TILDE_FENCE) {
            return true;
        }
        is_first = false;
    }
    false
}

fn try_match_math_at(text: &str, start: usize) -> Option<(usize, String, bool)> {
    let rem = text.get(start..)?;

    if start > 0 && text.as_bytes().get(start - 1) == Some(&b'\\') && rem.starts_with('$') {
        return None;
    }

    if let Some(after_open) = rem.strip_prefix(DISPLAY_DOLLAR_DELIM) {
        if after_open.starts_with(INLINE_DOLLAR_CHAR) {
            return None;
        }
        let close_rel = after_open.find(DISPLAY_DOLLAR_DELIM)?;
        let raw_inner = after_open.get(..close_rel)?;
        if contains_blank_line_or_fence(raw_inner) {
            return None;
        }
        let inner = raw_inner.trim();
        if inner.is_empty() {
            return None;
        }
        let end = start + DISPLAY_DOLLAR_DELIM.len() + close_rel + DISPLAY_DOLLAR_DELIM.len();
        return Some((end, inner.to_owned(), true));
    }

    if let Some(after_open) = rem.strip_prefix(DISPLAY_BRACKET_OPEN) {
        let close_rel = after_open.find(DISPLAY_BRACKET_CLOSE)?;
        let raw_inner = after_open.get(..close_rel)?;
        if contains_blank_line_or_fence(raw_inner) {
            return None;
        }
        let inner = raw_inner.trim();
        if inner.is_empty() {
            return None;
        }
        let end = start + DISPLAY_BRACKET_OPEN.len() + close_rel + DISPLAY_BRACKET_CLOSE.len();
        return Some((end, inner.to_owned(), true));
    }

    if let Some(after_open) = rem.strip_prefix(INLINE_PAREN_OPEN) {
        let close_rel = after_open.find(INLINE_PAREN_CLOSE)?;
        let raw_inner = after_open.get(..close_rel)?;
        if raw_inner.contains('\n') {
            return None;
        }
        let inner = raw_inner.trim();
        if inner.is_empty() {
            return None;
        }
        let end = start + INLINE_PAREN_OPEN.len() + close_rel + INLINE_PAREN_CLOSE.len();
        return Some((end, inner.to_owned(), false));
    }

    if let Some(after_open) = rem.strip_prefix('$') {
        let first_ch = after_open.chars().next()?;
        if first_ch == '$' || first_ch.is_whitespace() {
            return None;
        }
        let mut search_offset = 0usize;
        while search_offset < after_open.len() {
            let sub = after_open.get(search_offset..)?;
            let rel = sub.find('$')?;
            let candidate_close = search_offset + rel;
            let inside = after_open.get(..candidate_close)?;
            if inside.contains('\n') || inside.contains('`') {
                return None;
            }
            let escaped = candidate_close > 0
                && after_open.as_bytes().get(candidate_close - 1) == Some(&b'\\');
            if escaped {
                search_offset = candidate_close + 1;
                continue;
            }
            let prev_ch = inside.chars().last()?;
            let after_close = after_open.get(candidate_close + 1..).unwrap_or("");
            let followed_by_digit = after_close
                .chars()
                .next()
                .is_some_and(|ch| ch.is_ascii_digit());
            if prev_ch.is_whitespace() || matches!(prev_ch, '(' | '[') || followed_by_digit {
                return None;
            }
            let trimmed = inside.trim();
            if trimmed.is_empty() {
                return None;
            }
            let end = start + 1 + candidate_close + 1;
            return Some((end, trimmed.to_owned(), false));
        }
    }

    None
}

fn line_slice_at(text: &str, start: usize) -> &str {
    let rem = text.get(start..).unwrap_or("");
    match rem.find('\n') {
        Some(nl) => rem.get(..=nl).unwrap_or(rem),
        None => rem,
    }
}

fn advance_fenced_line(
    text: &str,
    offset: usize,
    in_fence: &mut Option<(char, usize)>,
) -> Option<usize> {
    let line = line_slice_at(text, offset);
    let trimmed_start = line.trim_start_matches(CONTAINER_PREFIX_CHARS);
    if let Some((fence_ch, fence_len)) = *in_fence {
        let run = trimmed_start.chars().take_while(|&c| c == fence_ch).count();
        if run >= fence_len
            && trimmed_start
                .get(fence_ch.len_utf8() * run..)
                .is_some_and(|s| s.trim().is_empty())
        {
            *in_fence = None;
        }
        return Some(line.len());
    }

    let first_ch = trimmed_start
        .chars()
        .next()
        .filter(|&c| c == '`' || c == '~')?;
    let run = trimmed_start.chars().take_while(|&c| c == first_ch).count();
    if run < MIN_FENCE_RUN {
        return None;
    }
    let rest = trimmed_start.get(first_ch.len_utf8() * run..).unwrap_or("");
    if first_ch == '`' && rest.contains('`') {
        return None;
    }
    *in_fence = Some((first_ch, run));
    Some(line.len())
}

fn skip_inline_code_span(text: &str, tick_start: usize) -> usize {
    let bytes = text.as_bytes();
    let mut i = tick_start;
    while bytes.get(i) == Some(&b'`') {
        i += 1;
    }
    let tick_len = i - tick_start;
    let ticks = text.get(tick_start..i).unwrap_or("");
    let line_rem = line_slice_at(text, i);
    match line_rem.find(ticks) {
        Some(close_rel) => i + close_rel + tick_len,
        None => i,
    }
}

pub(crate) fn shield_markdown_math(markdown: &str) -> (Cow<'_, str>, Vec<ShieldedMath>) {
    let normalized = normalize_single_line_fences(markdown);
    if !contains_any_math_marker(&normalized) {
        return (normalized, Vec::new());
    }

    let mut out: Option<String> = None;
    let mut copied_up_to = 0usize;
    let mut shielded = Vec::new();
    let mut in_fence: Option<(char, usize)> = None;
    let bytes = normalized.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let at_line_start = i == 0 || bytes.get(i - 1) == Some(&b'\n');
        if at_line_start && let Some(line_len) = advance_fenced_line(&normalized, i, &mut in_fence)
        {
            i += line_len;
            continue;
        }

        if bytes.get(i) == Some(&b'`') {
            i = skip_inline_code_span(&normalized, i);
            continue;
        }

        if let Some((match_end, latex, display)) = try_match_math_at(&normalized, i) {
            let buf = out.get_or_insert_with(|| {
                String::with_capacity(normalized.len() + SHIELD_BUFFER_PADDING)
            });
            if let Some(prefix) = normalized.get(copied_up_to..i) {
                buf.push_str(prefix);
            }
            let raw = normalized.get(i..match_end).unwrap_or("").to_owned();
            let idx = shielded.len();
            shielded.push(ShieldedMath {
                raw,
                latex,
                display,
            });
            buf.push_str(SHIELD_PREFIX);
            buf.push_str(&idx.to_string());
            buf.push(SHIELD_SUFFIX);
            i = match_end;
            copied_up_to = match_end;
        } else {
            let step = normalized
                .get(i..)
                .and_then(|s| s.chars().next())
                .map_or(1, char::len_utf8);
            i += step;
        }
    }

    let Some(mut buf) = out else {
        return (normalized, shielded);
    };
    if let Some(tail) = normalized.get(copied_up_to..) {
        buf.push_str(tail);
    }
    (Cow::Owned(buf), shielded)
}

fn split_line_ending(line: &str) -> (&str, &str) {
    if let Some(stripped) = line.strip_suffix("\r\n") {
        (stripped, "\r\n")
    } else if let Some(stripped) = line.strip_suffix('\n') {
        (stripped, "\n")
    } else {
        (line, "")
    }
}

fn parse_single_line_fence_body<'a>(
    trimmed: &'a str,
    after_open: &'a str,
) -> Option<(&'a str, &'a str)> {
    if trimmed.len() <= SINGLE_LINE_FENCE_MIN_LEN {
        return None;
    }
    let closing_rel = after_open.find(BACKTICK_FENCE)?;
    let after_closing = after_open
        .get(closing_rel + BACKTICK_FENCE.len()..)
        .unwrap_or("")
        .trim();
    let inside = after_open.get(..closing_rel).unwrap_or("").trim();
    if !after_closing.is_empty() || inside.is_empty() || inside.contains('`') {
        return None;
    }
    let space_idx = inside.find(' ')?;
    let lang = inside.get(..space_idx).unwrap_or("").trim();
    let code = inside.get(space_idx + 1..).unwrap_or("").trim();
    if lang.is_empty() || code.is_empty() {
        return None;
    }
    Some((lang, code))
}

pub(crate) fn normalize_single_line_fences(markdown: &str) -> Cow<'_, str> {
    if !markdown.contains(BACKTICK_FENCE) {
        return Cow::Borrowed(markdown);
    }
    let mut out: Option<String> = None;
    let mut copied_up_to = 0usize;
    let mut line_start = 0usize;
    let mut in_fence = false;

    for line in markdown.split_inclusive('\n') {
        let (content, ending) = split_line_ending(line);
        let trimmed = content.trim();
        if !in_fence && let Some(after_open) = trimmed.strip_prefix(BACKTICK_FENCE) {
            if let Some((lang, code)) = parse_single_line_fence_body(trimmed, after_open) {
                let buf = out.get_or_insert_with(|| {
                    String::with_capacity(markdown.len() + FENCE_REWRITE_PADDING)
                });
                if let Some(prefix) = markdown.get(copied_up_to..line_start) {
                    buf.push_str(prefix);
                }
                buf.push_str(BACKTICK_FENCE);
                buf.push_str(lang);
                buf.push('\n');
                buf.push_str(code);
                buf.push('\n');
                buf.push_str(BACKTICK_FENCE);
                buf.push_str(ending);
                line_start += line.len();
                copied_up_to = line_start;
                continue;
            }
            in_fence = true;
        } else if in_fence && trimmed.starts_with(BACKTICK_FENCE) {
            in_fence = false;
        }
        line_start += line.len();
    }

    let Some(mut buf) = out else {
        return Cow::Borrowed(markdown);
    };
    if let Some(tail) = markdown.get(copied_up_to..) {
        buf.push_str(tail);
    }
    Cow::Owned(buf)
}

pub(crate) fn stabilize_streaming_markdown(source: &str) -> Cow<'_, str> {
    if !source.contains(BACKTICK_FENCE)
        && !source.contains(TILDE_FENCE)
        && !source.contains(DISPLAY_DOLLAR_DELIM)
        && !source.contains(DISPLAY_BRACKET_OPEN)
    {
        return Cow::Borrowed(source);
    }
    let mut in_fence: Option<(char, usize)> = None;
    let mut open_display_math: Option<&'static str> = None;

    for line in source.lines() {
        let trimmed_start = line.trim_start_matches(CONTAINER_PREFIX_CHARS);
        if let Some((fence_ch, fence_len)) = in_fence {
            let run = trimmed_start.chars().take_while(|&c| c == fence_ch).count();
            if run >= fence_len
                && trimmed_start
                    .get(fence_ch.len_utf8() * run..)
                    .is_some_and(|s| s.trim().is_empty())
            {
                in_fence = None;
            }
            continue;
        }

        if let Some(first_ch) = trimmed_start
            .chars()
            .next()
            .filter(|&c| c == '`' || c == '~')
        {
            let run = trimmed_start.chars().take_while(|&c| c == first_ch).count();
            if run >= MIN_FENCE_RUN {
                let rest = trimmed_start.get(first_ch.len_utf8() * run..).unwrap_or("");
                if !(first_ch == '`' && rest.contains('`')) {
                    in_fence = Some((first_ch, run));
                    open_display_math = None;
                    continue;
                }
            }
        }

        let trimmed = trimmed_start.trim();
        if trimmed.is_empty() {
            open_display_math = None;
            continue;
        }

        if let Some(close_marker) = open_display_math {
            if trimmed.ends_with(close_marker) {
                open_display_math = None;
            }
            continue;
        }

        if let Some(after) = trimmed.strip_prefix(DISPLAY_DOLLAR_DELIM) {
            if !after.contains(DISPLAY_DOLLAR_DELIM) {
                open_display_math = Some(DISPLAY_DOLLAR_DELIM);
            }
        } else if let Some(after) = trimmed.strip_prefix(DISPLAY_BRACKET_OPEN)
            && !after.contains(DISPLAY_BRACKET_CLOSE)
        {
            open_display_math = Some(DISPLAY_BRACKET_CLOSE);
        }
    }

    if let Some((fence_ch, fence_len)) = in_fence {
        let closer: String = std::iter::repeat_n(fence_ch, fence_len).collect();
        return Cow::Owned(format!("{source}\n{closer}"));
    }
    if let Some(close_marker) = open_display_math {
        return Cow::Owned(format!("{source}\n{close_marker}"));
    }
    Cow::Borrowed(source)
}

/// Parses `markdown` into a strongly-typed [`MdDocument`] with pre-parsed [`MathNode`] trees,
/// inline/display math expansion, and unfenced ASCII-art promotion.
#[must_use]
pub fn parse_markdown_enriched(markdown: &str) -> MdDocument {
    parse(markdown)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FenceState {
    marker: char,
    len: usize,
}

#[derive(Default)]
struct StreamingEnrichedSlot {
    last_input: String,
    stream: crate::stream::StreamingMarkdown,
    last_used: u64,
}

impl StreamingEnrichedSlot {
    fn reset(&mut self) {
        if self.last_input.capacity() > MAX_CACHED_STREAM_INPUT_BYTES {
            self.last_input = String::new();
            self.stream = crate::stream::StreamingMarkdown::new();
        } else {
            self.last_input.clear();
            self.stream.clear();
        }
        self.last_used = 0;
    }
}

struct StreamingEnrichedCache {
    slots: [StreamingEnrichedSlot; STREAMING_CACHE_CAPACITY],
    clock: u64,
}

impl Default for StreamingEnrichedCache {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_slot_idx| StreamingEnrichedSlot::default()),
            clock: 0,
        }
    }
}

impl StreamingEnrichedCache {
    const fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn invalidate_matching(&mut self, markdown: &str) {
        for slot in &mut self.slots {
            if !slot.last_input.is_empty() && markdown.starts_with(slot.last_input.as_str()) {
                slot.reset();
            }
        }
    }

    fn select_best_prefix_slot(&self, markdown: &str) -> Option<usize> {
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        let mut best_used = 0u64;
        for (idx, slot) in self.slots.iter().enumerate() {
            if !slot.last_input.is_empty() && markdown.starts_with(slot.last_input.as_str()) {
                let len = slot.last_input.len();
                if best_idx.is_none()
                    || len > best_len
                    || (len == best_len && slot.last_used > best_used)
                {
                    best_idx = Some(idx);
                    best_len = len;
                    best_used = slot.last_used;
                }
            }
        }
        best_idx
    }

    fn select_eviction_slot(&self) -> usize {
        if let Some(empty_idx) = self.slots.iter().position(|s| s.last_input.is_empty()) {
            return empty_idx;
        }
        let mut victim_idx = 0usize;
        let mut oldest_used = u64::MAX;
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.last_used < oldest_used {
                oldest_used = slot.last_used;
                victim_idx = idx;
            }
        }
        victim_idx
    }

    fn advance_view<R>(
        &mut self,
        markdown: &str,
        f: impl FnOnce(&crate::stream::StreamingMarkdownView<'_>) -> R,
    ) -> R {
        if markdown.is_empty() {
            let view = crate::stream::StreamingMarkdownView::new(
                &[],
                EMPTY_COMMITTED_SOURCE,
                EMPTY_COMMITTED_SOURCE,
                Vec::new(),
            );
            return f(&view);
        }
        let tick = self.next_tick();
        if let Some(hit_idx) = self.select_best_prefix_slot(markdown)
            && let Some(slot) = self.slots.get_mut(hit_idx)
        {
            if let Some(delta) = markdown.strip_prefix(slot.last_input.as_str())
                && !delta.is_empty()
            {
                slot.stream.push(delta);
                slot.last_input.push_str(delta);
            }
            slot.last_used = tick;
            let view = slot.stream.snapshot_cached_view();
            return f(&view);
        }
        let victim_idx = self.select_eviction_slot();
        if let Some(slot) = self.slots.get_mut(victim_idx) {
            slot.reset();
            slot.stream.push(markdown);
            slot.last_input.push_str(markdown);
            slot.last_used = tick;
            let view = slot.stream.snapshot_cached_view();
            return f(&view);
        }
        let stabilized = stabilize_streaming_markdown(markdown);
        let full_doc = parse(&stabilized);
        let view = crate::stream::StreamingMarkdownView::new(
            &[],
            EMPTY_COMMITTED_SOURCE,
            markdown,
            full_doc.blocks,
        );
        f(&view)
    }
}

thread_local! {
    static STREAMING_ENRICHED_CACHE: std::cell::RefCell<StreamingEnrichedCache> =
        std::cell::RefCell::new(StreamingEnrichedCache::default());
}

pub(crate) fn contains_link_reference_definition(markdown: &str) -> bool {
    if !markdown.contains(LINK_REF_CLOSE_COLON) {
        return false;
    }
    let mut in_fence: Option<FenceState> = None;
    let mut open_label = false;
    for line in markdown.lines() {
        let trimmed_start = line.trim_start_matches(CONTAINER_PREFIX_CHARS);
        if let Some(fence) = in_fence {
            let run = trimmed_start
                .chars()
                .take_while(|&c| c == fence.marker)
                .count();
            if run >= fence.len
                && trimmed_start
                    .get(fence.marker.len_utf8() * run..)
                    .is_some_and(|s| s.trim().is_empty())
            {
                in_fence = None;
            }
            continue;
        }
        if let Some(first_ch) = trimmed_start
            .chars()
            .next()
            .filter(|&c| c == BACKTICK_CHAR || c == TILDE_CHAR)
        {
            let run = trimmed_start.chars().take_while(|&c| c == first_ch).count();
            if run >= MIN_FENCE_RUN {
                let rest = trimmed_start.get(first_ch.len_utf8() * run..).unwrap_or("");
                if !(first_ch == BACKTICK_CHAR && rest.contains(BACKTICK_CHAR)) {
                    in_fence = Some(FenceState {
                        marker: first_ch,
                        len: run,
                    });
                    open_label = false;
                    continue;
                }
            }
        }
        if trimmed_start.trim().is_empty() {
            open_label = false;
            continue;
        }
        if trimmed_start.starts_with(LINK_REF_OPEN_CHAR) {
            if trimmed_start.contains(LINK_REF_CLOSE_COLON) {
                return true;
            }
            open_label = !trimmed_start.contains(LINK_REF_CLOSE_CHAR);
        } else if open_label {
            if trimmed_start.contains(LINK_REF_CLOSE_COLON) {
                return true;
            }
            if trimmed_start.contains(LINK_REF_CLOSE_CHAR) {
                open_label = false;
            }
        }
    }
    false
}

/// Evaluates `f` on a zero-clone [`crate::stream::StreamingMarkdownView`] for streaming `markdown` (`L180.F`).
///
/// Each incremental streaming tick parses only the newly appended delta and pending tail ($O(\Delta)$)
/// without cloning already-committed [`crate::MdBlock`] AST nodes or reparsing unchanged tails.
pub fn with_streaming_markdown_view<R>(
    markdown: &str,
    f: impl FnOnce(&crate::stream::StreamingMarkdownView<'_>) -> R,
) -> R {
    if contains_link_reference_definition(markdown) {
        STREAMING_ENRICHED_CACHE.with(|cell| match cell.try_borrow_mut() {
            Ok(mut cache) => cache.invalidate_matching(markdown),
            Err(borrow_err) => {
                tracing::trace!(
                    error = %borrow_err,
                    "skipping streaming markdown cache invalidation during re-entrant call"
                );
            }
        });
        let stabilized = stabilize_streaming_markdown(markdown);
        let full_doc = parse(&stabilized);
        let view = crate::stream::StreamingMarkdownView::new(
            &[],
            EMPTY_COMMITTED_SOURCE,
            markdown,
            full_doc.blocks,
        );
        return f(&view);
    }
    STREAMING_ENRICHED_CACHE.with(|cell| match cell.try_borrow_mut() {
        Ok(mut cache) => cache.advance_view(markdown, f),
        Err(borrow_err) => {
            tracing::trace!(
                error = %borrow_err,
                "re-entrant with_streaming_markdown_view fallback"
            );
            let stabilized = stabilize_streaming_markdown(markdown);
            let full_doc = parse(&stabilized);
            let view = crate::stream::StreamingMarkdownView::new(
                &[],
                EMPTY_COMMITTED_SOURCE,
                markdown,
                full_doc.blocks,
            );
            f(&view)
        }
    })
}

fn serialize_view_json(
    view: &crate::stream::StreamingMarkdownView<'_>,
) -> Result<String, serde_json::Error> {
    serde_json::to_string(view)
}

fn view_to_owned_document(view: &crate::stream::StreamingMarkdownView<'_>) -> MdDocument {
    view.to_document()
}

/// Serializes incremental streaming `markdown` directly to [`MdDocument`] JSON without cloning
/// committed AST blocks on each delta (`L180.F`).
///
/// # Errors
/// Returns [`serde_json::Error`] if JSON serialization fails.
pub fn serialize_markdown_streaming_enriched(markdown: &str) -> Result<String, serde_json::Error> {
    with_streaming_markdown_view(markdown, serialize_view_json)
}

/// Parses streaming `markdown` incrementally into a strongly-typed [`MdDocument`] (`L177.C.1`, `L180.F`).
///
/// Reuses a thread-local [`crate::StreamingMarkdown`] prefix cache so each streaming tick parses
/// only the newly appended delta and pending tail ($O(1)$ per chunk, $O(N)$ total across the turn),
/// while stabilizing unclosed trailing code fences (` ``` `, `~~~`) and display math blocks
/// (`$$`, `\[`), and falling back to cohesive full-document parsing when `CommonMark` link
/// reference definitions (`[label]: url`) are present.
#[must_use]
pub fn parse_markdown_streaming_enriched(markdown: &str) -> MdDocument {
    with_streaming_markdown_view(markdown, view_to_owned_document)
}

/// Expands inline math inside a single text string into a vector of [`MdInline`] nodes.
#[must_use]
pub fn expand_inline_math_nodes(text: &str) -> Vec<MdInline> {
    expand_text_to_inlines(text, &[])
}

fn is_math_code_language(language: &CodeLanguage) -> bool {
    let CodeLanguage::Named(lang) = language else {
        return false;
    };
    let trimmed = lang.trim();
    trimmed.eq_ignore_ascii_case(MATH_LANG_LATEX)
        || trimmed.eq_ignore_ascii_case(MATH_LANG_MATH)
        || trimmed.eq_ignore_ascii_case(MATH_LANG_TEX)
}

fn inlines_have_unshielded_math(inlines: &[MdInline]) -> bool {
    inlines.iter().any(|inline| match inline {
        MdInline::Text(text) => contains_any_math_marker(text),
        MdInline::Math { display: true, .. } => true,
        MdInline::Emphasis(children)
        | MdInline::Strong(children)
        | MdInline::Strikethrough(children)
        | MdInline::Link { children, .. } => inlines_have_unshielded_math(children),
        MdInline::Code(_)
        | MdInline::Math { display: false, .. }
        | MdInline::ResourceLink { .. }
        | MdInline::Image { .. }
        | MdInline::SoftBreak
        | MdInline::HardBreak
        | MdInline::TaskMarker(_) => false,
    })
}

fn blocks_have_unshielded_math(blocks: &[MdBlock]) -> bool {
    blocks.iter().any(|block| match block {
        MdBlock::Paragraph { inlines } | MdBlock::Heading { inlines, .. } => {
            inlines_have_unshielded_math(inlines)
        }
        MdBlock::CodeBlock { language, .. } => is_math_code_language(language),
        MdBlock::BlockQuote { blocks: nested } => blocks_have_unshielded_math(nested),
        MdBlock::List { items, .. } => items
            .iter()
            .any(|item| blocks_have_unshielded_math(&item.blocks)),
        MdBlock::Table { header, rows, .. } => {
            header.iter().any(|cell| inlines_have_unshielded_math(cell))
                || rows
                    .iter()
                    .any(|row| row.iter().any(|cell| inlines_have_unshielded_math(cell)))
        }
        MdBlock::Math { .. } | MdBlock::ThematicBreak | MdBlock::Html { .. } => false,
    })
}

/// Restores shielded math tokens in `blocks` into [`MdInline::Math`] and promotes display math
/// paragraphs into [`MdBlock::Math`].
pub(crate) fn restore_and_promote_math_in_blocks(
    blocks: &mut [MdBlock],
    shielded: &[ShieldedMath],
) {
    if shielded.is_empty() && !blocks_have_unshielded_math(blocks) {
        return;
    }
    for block in blocks.iter_mut() {
        restore_and_promote_block(block, shielded);
    }
}

fn restore_and_promote_block(block: &mut MdBlock, shielded: &[ShieldedMath]) {
    match block {
        MdBlock::Paragraph { inlines } => {
            let expanded = restore_inlines(inlines, shielded);
            if let Some(math_block) = try_promote_paragraph_to_math_block(&expanded) {
                *block = math_block;
                return;
            }
            if let Some(raw_text) = extract_plain_multiline_text(&expanded) {
                let trimmed = raw_text.trim();
                let inner_opt = trimmed
                    .strip_prefix(DISPLAY_DOLLAR_DELIM)
                    .and_then(|s| s.strip_suffix(DISPLAY_DOLLAR_DELIM))
                    .or_else(|| {
                        trimmed
                            .strip_prefix(DISPLAY_BRACKET_OPEN)
                            .and_then(|s| s.strip_suffix(DISPLAY_BRACKET_CLOSE))
                    });
                if let Some(inner) = inner_opt {
                    let latex = inner.trim().to_owned();
                    if !latex.is_empty() {
                        let ast = parse_latex(&latex);
                        *block = MdBlock::Math { latex, ast };
                        return;
                    }
                }
            }
            *inlines = expanded;
        }
        MdBlock::Heading { inlines, .. } => {
            *inlines = restore_inlines(inlines, shielded);
        }
        MdBlock::CodeBlock { language, lines } => {
            if !shielded.is_empty() {
                for line in lines.iter_mut() {
                    for span in &mut line.spans {
                        if span.text.contains(SHIELD_PREFIX) {
                            span.text = restore_shielded_text(&span.text, shielded);
                        }
                    }
                }
            }
            if is_math_code_language(language) {
                let raw_latex = lines
                    .iter()
                    .map(HighlightedLine::text)
                    .collect::<Vec<_>>()
                    .join("\n");
                let latex = raw_latex.trim().to_owned();
                if !latex.is_empty() {
                    let ast = parse_latex(&latex);
                    *block = MdBlock::Math { latex, ast };
                }
            }
        }
        MdBlock::Math { latex, ast } => {
            if !shielded.is_empty() && latex.contains(SHIELD_PREFIX) {
                let restored = restore_shielded_text(latex, shielded);
                if restored != *latex {
                    *ast = parse_latex(&restored);
                    *latex = restored;
                }
            }
        }
        MdBlock::BlockQuote { blocks } => {
            restore_and_promote_math_in_blocks(blocks, shielded);
        }
        MdBlock::List { items, .. } => {
            for item in items.iter_mut() {
                restore_and_promote_math_in_blocks(&mut item.blocks, shielded);
            }
        }
        MdBlock::Table { header, rows, .. } => {
            for cell in header.iter_mut() {
                *cell = restore_inlines(cell, shielded);
            }
            for row in rows.iter_mut() {
                for cell in row.iter_mut() {
                    *cell = restore_inlines(cell, shielded);
                }
            }
        }
        MdBlock::ThematicBreak => {}
        MdBlock::Html { raw } => {
            if !shielded.is_empty() && raw.contains(SHIELD_PREFIX) {
                *raw = restore_shielded_text(raw, shielded);
            }
        }
    }
}

fn try_promote_paragraph_to_math_block(inlines: &[MdInline]) -> Option<MdBlock> {
    let mut non_empty = Vec::new();
    for item in inlines {
        match item {
            MdInline::SoftBreak | MdInline::HardBreak => {}
            MdInline::Text(text) if text.trim().is_empty() => {}
            other => non_empty.push(other),
        }
    }
    if non_empty.len() != 1 {
        return None;
    }
    if let Some(MdInline::Math {
        latex,
        display: true,
        ast,
    }) = non_empty.first()
    {
        return Some(MdBlock::Math {
            latex: latex.clone(),
            ast: ast.clone(),
        });
    }
    None
}

fn restore_inlines(inlines: &[MdInline], shielded: &[ShieldedMath]) -> Vec<MdInline> {
    let mut out = Vec::new();
    for inline in inlines {
        match inline {
            MdInline::Text(text) => {
                out.extend(expand_text_to_inlines(text, shielded));
            }
            MdInline::Code(code) => {
                out.push(MdInline::Code(restore_shielded_text(code, shielded)));
            }
            MdInline::Math {
                latex,
                display,
                ast,
            } => {
                out.push(MdInline::Math {
                    latex: latex.clone(),
                    display: *display,
                    ast: ast.clone(),
                });
            }
            MdInline::Emphasis(children) => {
                out.push(MdInline::Emphasis(restore_inlines(children, shielded)));
            }
            MdInline::Strong(children) => {
                out.push(MdInline::Strong(restore_inlines(children, shielded)));
            }
            MdInline::Strikethrough(children) => {
                out.push(MdInline::Strikethrough(restore_inlines(children, shielded)));
            }
            MdInline::Link {
                url,
                title,
                children,
            } => {
                out.push(MdInline::Link {
                    url: restore_shielded_text(url, shielded),
                    title: title.as_ref().map(|t| restore_shielded_text(t, shielded)),
                    children: restore_inlines(children, shielded),
                });
            }
            MdInline::ResourceLink {
                kind,
                label,
                raw_text,
            } => {
                out.push(MdInline::ResourceLink {
                    kind: kind.clone(),
                    label: restore_shielded_text(label, shielded),
                    raw_text: restore_shielded_text(raw_text, shielded),
                });
            }
            MdInline::Image { url, alt } => {
                out.push(MdInline::Image {
                    url: restore_shielded_text(url, shielded),
                    alt: restore_shielded_text(alt, shielded),
                });
            }
            MdInline::SoftBreak => out.push(MdInline::SoftBreak),
            MdInline::HardBreak => out.push(MdInline::HardBreak),
            MdInline::TaskMarker(state) => out.push(MdInline::TaskMarker(*state)),
        }
    }
    out
}

fn parse_shield_index(raw: &str) -> Option<usize> {
    if raw.is_empty() {
        return None;
    }
    raw.bytes().try_fold(0usize, |acc, b| {
        if b.is_ascii_digit() {
            acc.checked_mul(10)?.checked_add(usize::from(b - b'0'))
        } else {
            None
        }
    })
}

fn expand_text_to_inlines(text: &str, shielded: &[ShieldedMath]) -> Vec<MdInline> {
    let mut out = Vec::new();
    let mut cursor = 0usize;

    while let Some(tail) = text.get(cursor..)
        && let Some(rel_start) = tail.find(SHIELD_PREFIX)
    {
        let token_start = cursor + rel_start;
        let num_start = token_start + SHIELD_PREFIX.len();
        if let Some(after_prefix) = text.get(num_start..)
            && let Some(rel_end) = after_prefix.find(SHIELD_SUFFIX)
        {
            let num_end = num_start + rel_end;
            if let Some(idx_str) = text.get(num_start..num_end)
                && let Some(idx) = parse_shield_index(idx_str)
                && let Some(entry) = shielded.get(idx)
            {
                if token_start > cursor
                    && let Some(before) = text.get(cursor..token_start)
                {
                    append_unshielded_math_segments(before, &mut out);
                }
                let ast: MathNode = parse_latex(&entry.latex);
                out.push(MdInline::Math {
                    latex: entry.latex.clone(),
                    display: entry.display,
                    ast,
                });
                cursor = num_end + SHIELD_SUFFIX.len_utf8();
                continue;
            }
        }
        let step = text
            .get(token_start..)
            .and_then(|s| s.chars().next())
            .map_or(1, char::len_utf8);
        if let Some(skipped) = text.get(cursor..token_start + step) {
            append_unshielded_math_segments(skipped, &mut out);
        }
        cursor = token_start + step;
    }

    if cursor < text.len()
        && let Some(rem) = text.get(cursor..)
    {
        append_unshielded_math_segments(rem, &mut out);
    }
    out
}

fn append_unshielded_math_segments(text: &str, out: &mut Vec<MdInline>) {
    for seg in split_inline_math(text) {
        match seg {
            InlineMathSegment::Text(plain) => {
                if !plain.is_empty() {
                    out.push(MdInline::Text(plain));
                }
            }
            InlineMathSegment::Math { latex, display } => {
                let ast = parse_latex(&latex);
                out.push(MdInline::Math {
                    latex,
                    display,
                    ast,
                });
            }
        }
    }
}

pub(crate) fn restore_shielded_text(text: &str, shielded: &[ShieldedMath]) -> String {
    if !text.contains(SHIELD_PREFIX) {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while let Some(tail) = text.get(cursor..)
        && let Some(rel_start) = tail.find(SHIELD_PREFIX)
    {
        let token_start = cursor + rel_start;
        let num_start = token_start + SHIELD_PREFIX.len();
        if let Some(after_prefix) = text.get(num_start..)
            && let Some(rel_end) = after_prefix.find(SHIELD_SUFFIX)
        {
            let num_end = num_start + rel_end;
            if let Some(idx_str) = text.get(num_start..num_end)
                && let Some(idx) = parse_shield_index(idx_str)
                && let Some(entry) = shielded.get(idx)
            {
                if let Some(before) = text.get(cursor..token_start) {
                    out.push_str(before);
                }
                out.push_str(&entry.raw);
                cursor = num_end + SHIELD_SUFFIX.len_utf8();
                continue;
            }
        }
        let step = text
            .get(token_start..)
            .and_then(|s| s.chars().next())
            .map_or(1, char::len_utf8);
        if let Some(skipped) = text.get(cursor..token_start + step) {
            out.push_str(skipped);
        }
        cursor = token_start + step;
    }
    if cursor < text.len()
        && let Some(rem) = text.get(cursor..)
    {
        out.push_str(rem);
    }
    out
}

#[cfg(test)]
pub(crate) fn clear_streaming_enriched_cache_for_tests() {
    STREAMING_ENRICHED_CACHE.with(|cell| match cell.try_borrow_mut() {
        Ok(mut cache) => {
            for slot in &mut cache.slots {
                slot.reset();
            }
            cache.clock = 0;
        }
        Err(err) => {
            tracing::trace!(
                error = %err,
                "skipping test cache clear during re-entrant borrow"
            );
        }
    });
}
