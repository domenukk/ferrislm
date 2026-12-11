//! Incremental parsing of a streamed assistant message.
//!
//! [`StreamingMarkdown`] accumulates deltas and splits the text into a *committed* prefix —
//! blocks that no later delta can change — and a *tail* that is re-parsed on demand. A commit
//! point is the end of a blank line that lies outside an open fence or raw HTML block, provided
//! the content after it cannot continue the block before it:
//!
//! * a following line indented by four or more columns could be an indented code block or a
//!   list-item continuation, so it never ends the prefix;
//! * when the prefix ends in a list, a following list marker or a two-column indent would
//!   extend that list (loose lists), so the boundary is skipped;
//! * a boundary whose following line is not yet known (or is a partial line that could still
//!   become a list marker) is left undecided until more text arrives.
//!
//! Known limitation: `CommonMark` link reference definitions that appear *after* their use are
//! not applied retroactively to committed blocks. `finish` therefore equals a full parse for
//! all documents that do not rely on forward reference definitions.

use std::borrow::Cow;

use pulldown_cmark::{Event, Options, Parser, TagEnd};
use serde::ser::{Serialize, SerializeSeq, SerializeStruct, Serializer};

use crate::{
    ast::{MdBlock, MdDocument},
    parse::parse,
    stream_delta::StreamingMarkdownDeltaView,
};

const DOC_STRUCT_NAME: &str = "MdDocument";
const BLOCKS_FIELD_NAME: &str = "blocks";
const DOC_FIELD_COUNT: usize = 1;
const EMPTY_STR: &str = "";

/// Parser options mirroring `crate::parse::PARSER_OPTIONS` for zero-AST list boundary checks.
const STREAM_PARSER_OPTIONS: Options = Options::ENABLE_TABLES
    .union(Options::ENABLE_STRIKETHROUGH)
    .union(Options::ENABLE_TASKLISTS);

#[cfg(test)]
thread_local! {
    pub(crate) static STREAM_FULL_PARSE_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static STREAM_PARSED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn parse_stream_segment(segment: &str) -> MdDocument {
    #[cfg(test)]
    STREAM_FULL_PARSE_COUNT.with(|count| count.set(count.get() + 1));
    #[cfg(test)]
    STREAM_PARSED_BYTES.with(|bytes| bytes.set(bytes.get() + segment.len()));
    parse(segment)
}

/// Minimum run of backticks or tildes that opens a fence.
const FENCE_MIN_LEN: usize = 3;
/// Maximum indentation of an HTML block start line.
const MAX_HTML_BLOCK_INDENT: usize = 3;
/// Indentation at which a line becomes an indented code block / item continuation.
const INDENTED_CODE_INDENT: usize = 4;
/// Indentation at which a line may continue a preceding list item.
const LIST_CONTINUATION_INDENT: usize = 2;
/// Column width of a tab when measuring indentation.
const TAB_STOP: usize = 4;
/// Longest ordered-list number `CommonMark` accepts.
const MAX_ORDERED_MARKER_DIGITS: usize = 9;
/// Characters that start a bullet list item.
const BULLET_MARKERS: &[char] = &['-', '*', '+'];
/// Characters that may follow a list marker.
const MARKER_TERMINATORS: &[char] = &[' ', '\t'];
/// Characters that may follow an ordered-list number.
const ORDERED_DELIMITERS: &[char] = &['.', ')'];
/// Prefix characters stripped before looking for a fence (block-quote markers and indent).
const CONTAINER_PREFIX: &[char] = &[' ', '\t', '>'];

/// Raw HTML block openers that end only at an explicit terminator (`CommonMark` types 1–5), so a
/// blank line inside them is not a commit point.
const RAW_HTML_BLOCKS: &[(&str, &str)] = &[
    ("<script", "</script>"),
    ("<pre", "</pre>"),
    ("<style", "</style>"),
    ("<textarea", "</textarea>"),
    ("<!--", "-->"),
    ("<?", "?>"),
    ("<![cdata[", "]]>"),
];
/// `<!DOCTYPE`-style declarations: `<!` followed by an ASCII letter, closed by `>`.
const HTML_DECLARATION_OPEN: &str = "<!";
const HTML_DECLARATION_CLOSE: &str = ">";

/// Zero-clone borrowed snapshot view combining already-committed [`MdBlock`]s (`&'a [MdBlock]`)
/// with the stabilized tail blocks (`Cow<'a, [MdBlock]>`) for a single streaming tick (`L180.F`).
///
/// Serializing [`StreamingMarkdownView`] produces the exact same `{"blocks":[...]}` JSON schema as
/// [`MdDocument`] without cloning `committed` blocks on every token delta.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingMarkdownView<'a> {
    committed: &'a [MdBlock],
    committed_source: &'a str,
    pending_source: &'a str,
    tail_blocks: Cow<'a, [MdBlock]>,
}

struct ChainedBlocks<'a> {
    committed: &'a [MdBlock],
    tail: &'a [MdBlock],
}

impl Serialize for ChainedBlocks<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let total = self.committed.len().saturating_add(self.tail.len());
        let mut seq = serializer.serialize_seq(Some(total))?;
        for block in self.committed.iter().chain(self.tail.iter()) {
            seq.serialize_element(block)?;
        }
        seq.end()
    }
}

impl Serialize for StreamingMarkdownView<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut st = serializer.serialize_struct(DOC_STRUCT_NAME, DOC_FIELD_COUNT)?;
        st.serialize_field(
            BLOCKS_FIELD_NAME,
            &ChainedBlocks {
                committed: self.committed,
                tail: self.tail_blocks.as_ref(),
            },
        )?;
        st.end()
    }
}

impl<'a> StreamingMarkdownView<'a> {
    /// Construct a view wrapping borrowed committed blocks/text and owned tail blocks.
    #[must_use]
    pub const fn new(
        committed: &'a [MdBlock],
        committed_source: &'a str,
        pending_source: &'a str,
        tail_blocks: Vec<MdBlock>,
    ) -> Self {
        Self {
            committed,
            committed_source,
            pending_source,
            tail_blocks: Cow::Owned(tail_blocks),
        }
    }

    /// Construct a fully borrowed view wrapping committed and cached tail block slices (`0` clones).
    #[must_use]
    pub const fn from_borrowed(
        committed: &'a [MdBlock],
        committed_source: &'a str,
        pending_source: &'a str,
        tail_blocks: &'a [MdBlock],
    ) -> Self {
        Self {
            committed,
            committed_source,
            pending_source,
            tail_blocks: Cow::Borrowed(tail_blocks),
        }
    }

    /// Borrowed slice of immutable committed [`MdBlock`]s (`0` clones).
    #[must_use]
    pub const fn committed_blocks(&self) -> &'a [MdBlock] {
        self.committed
    }

    /// Borrowed slice of stabilized in-progress tail [`MdBlock`]s for this tick.
    #[must_use]
    pub fn tail_blocks(&self) -> &[MdBlock] {
        self.tail_blocks.as_ref()
    }

    /// Borrowed UTF-8 source text of all committed blocks so far.
    #[must_use]
    pub const fn committed_text(&self) -> &'a str {
        self.committed_source
    }

    /// Borrowed UTF-8 source text of the un-committed pending tail.
    #[must_use]
    pub const fn pending_text(&self) -> &'a str {
        self.pending_source
    }

    /// Total number of blocks (`committed + tail`).
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.committed.len().saturating_add(self.tail_blocks.len())
    }

    /// Iterate over all blocks (`committed` followed by `tail`) without cloning.
    pub fn iter_blocks(&self) -> impl Iterator<Item = &MdBlock> {
        self.committed.iter().chain(self.tail_blocks.iter())
    }

    /// Materialize an owned [`MdDocument`] from this borrowed view when an owned AST container is required.
    #[must_use]
    pub fn to_document(&self) -> MdDocument {
        let mut blocks = Vec::with_capacity(self.block_count());
        blocks.extend_from_slice(self.committed);
        blocks.extend_from_slice(self.tail_blocks.as_ref());
        MdDocument::new(blocks)
    }

    /// Consume this view into an owned [`MdDocument`], moving owned `tail_blocks` without re-cloning them.
    #[must_use]
    pub fn into_document(self) -> MdDocument {
        if self.committed.is_empty() {
            return MdDocument::new(self.tail_blocks.into_owned());
        }
        let mut blocks = Vec::with_capacity(self.block_count());
        blocks.extend_from_slice(self.committed);
        match self.tail_blocks {
            Cow::Borrowed(slice) => blocks.extend_from_slice(slice),
            Cow::Owned(tail) => blocks.extend(tail),
        }
        MdDocument::new(blocks)
    }
}

/// Incremental markdown parser for streamed text.
#[derive(Debug, Default, Clone)]
pub struct StreamingMarkdown {
    committed: Vec<MdBlock>,
    committed_source: String,
    cached_tail: Vec<MdBlock>,
    pending: String,
    /// Byte offset in `pending` up to which every candidate boundary has been rejected; it is
    /// reset whenever the pending text shifts.
    rejected_up_to: usize,
    /// Whether `pending` currently holds an undecided blank-line boundary awaiting lookahead.
    awaiting_lookahead: bool,
    /// Whether `pending` changed since `cached_tail` was last parsed.
    tail_dirty: bool,
}

impl StreamingMarkdown {
    /// Creates an empty stream.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            committed: Vec::new(),
            committed_source: String::new(),
            cached_tail: Vec::new(),
            pending: String::new(),
            rejected_up_to: 0,
            awaiting_lookahead: false,
            tail_dirty: false,
        }
    }

    /// Resets the stream back to empty while retaining allocated `String` and `Vec` capacities.
    pub fn clear(&mut self) {
        self.committed.clear();
        self.committed_source.clear();
        self.cached_tail.clear();
        self.pending.clear();
        self.rejected_up_to = 0;
        self.awaiting_lookahead = false;
        self.tail_dirty = false;
    }

    /// Appends a delta and commits any prefix that can no longer change.
    pub fn push(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        self.pending.push_str(delta);
        self.tail_dirty = true;
        if !self.awaiting_lookahead && !delta.contains('\n') {
            return;
        }
        self.commit_stable_prefix();
    }

    /// Appends `delta` and returns `(newly_committed_blocks, newly_committed_source)` as borrowed
    /// incremental slices in $O(\Delta)$ with zero cloning of prior committed blocks (`L180.F`).
    pub fn push_delta(&mut self, delta: &str) -> (&[MdBlock], &str) {
        let prev_blocks = self.committed.len();
        let prev_bytes = self.committed_source.len();
        self.push(delta);
        let new_blocks = self.committed.get(prev_blocks..).unwrap_or(&[]);
        let new_text = self.committed_source.get(prev_bytes..).unwrap_or(EMPTY_STR);
        (new_blocks, new_text)
    }

    /// Blocks that no later delta can change.
    #[must_use]
    pub fn committed(&self) -> &[MdBlock] {
        &self.committed
    }

    /// Incremental slice of committed blocks starting at `block_offset` (`0` clones).
    #[must_use]
    pub fn committed_since(&self, block_offset: usize) -> &[MdBlock] {
        let clamped = block_offset.min(self.committed.len());
        self.committed.get(clamped..).unwrap_or(&[])
    }

    /// Borrowed source text of all committed blocks so far (`0` clones).
    #[must_use]
    pub fn committed_text(&self) -> &str {
        &self.committed_source
    }

    /// Incremental borrowed source slice of committed text starting at `byte_offset`.
    #[must_use]
    pub fn committed_text_since(&self, byte_offset: usize) -> &str {
        if byte_offset >= self.committed_source.len() {
            return EMPTY_STR;
        }
        let safe_start = self.committed_source.ceil_char_boundary(byte_offset);
        self.committed_source.get(safe_start..).unwrap_or(EMPTY_STR)
    }

    /// The not-yet-committed source text.
    #[must_use]
    pub fn pending_text(&self) -> &str {
        &self.pending
    }

    /// The in-progress remainder parsed as-is.
    #[must_use]
    pub fn tail(&self) -> MdDocument {
        parse_stream_segment(&self.pending)
    }

    /// Returns a zero-clone [`StreamingMarkdownView`] borrowing `self.committed` (`&[MdBlock]`)
    /// and reusing `self.cached_tail` when clean or parsing only the stabilized `self.pending` tail
    /// in $O(\Delta)$ (`L180.F`).
    #[must_use]
    pub fn snapshot_view(&self) -> StreamingMarkdownView<'_> {
        if !self.tail_dirty {
            return StreamingMarkdownView::from_borrowed(
                &self.committed,
                &self.committed_source,
                &self.pending,
                &self.cached_tail,
            );
        }
        let tail_blocks = if self.pending.is_empty() {
            Vec::new()
        } else {
            let stabilized = crate::math::enrich::stabilize_streaming_markdown(&self.pending);
            parse_stream_segment(&stabilized).blocks
        };
        StreamingMarkdownView::new(
            &self.committed,
            &self.committed_source,
            &self.pending,
            tail_blocks,
        )
    }

    fn refresh_cached_tail(&mut self) {
        if self.tail_dirty {
            self.cached_tail.clear();
            if !self.pending.is_empty() {
                let stabilized = crate::math::enrich::stabilize_streaming_markdown(&self.pending);
                self.cached_tail = parse_stream_segment(&stabilized).blocks;
            }
            self.tail_dirty = false;
        }
    }

    /// Updates the cached stabilized tail when `pending` changed and returns a fully borrowed
    /// [`StreamingMarkdownView`] with zero `self.committed` clones and zero duplicate tail parses (`L180.F`).
    #[must_use]
    pub fn snapshot_cached_view(&mut self) -> StreamingMarkdownView<'_> {
        self.refresh_cached_tail();
        StreamingMarkdownView::from_borrowed(
            &self.committed,
            &self.committed_source,
            &self.pending,
            &self.cached_tail,
        )
    }

    /// Updates the cached stabilized tail when `pending` changed and returns a zero-clone
    /// [`StreamingMarkdownDeltaView`] containing only committed blocks at or after
    /// `committed_offset` (or all committed blocks when `reset` is `true`) along with the current
    /// stabilized tail blocks.
    #[must_use]
    pub fn delta_view_since(
        &mut self,
        committed_offset: usize,
        reset: bool,
    ) -> StreamingMarkdownDeltaView<'_> {
        self.refresh_cached_tail();
        let committed_total = self.committed.len();
        let start = if reset { 0 } else { committed_offset };
        StreamingMarkdownDeltaView {
            reset,
            committed_total,
            new_committed_blocks: self.committed_since(start),
            tail_blocks: &self.cached_tail,
        }
    }

    /// Returns a non-consuming owned [`MdDocument`] combining committed blocks with the stabilized
    /// in-progress tail (`L177.C.1`).
    ///
    /// Prefer [`Self::snapshot_cached_view`], [`Self::snapshot_view`], [`Self::push_delta`], or
    /// [`Self::committed_since`] in per-token streaming loops to avoid copying committed AST blocks.
    #[must_use]
    pub fn snapshot(&self) -> MdDocument {
        self.snapshot_view().into_document()
    }

    /// Consumes the stream and returns the complete document.
    #[must_use]
    pub fn finish(self) -> MdDocument {
        let mut blocks = self.committed;
        if !self.pending.is_empty() {
            blocks.extend(parse_stream_segment(&self.pending).blocks);
        }
        MdDocument::new(blocks)
    }

    fn commit_stable_prefix(&mut self) {
        let candidates = boundary_candidates(&self.pending);
        let mut last_decided = self.rejected_up_to;
        let mut saw_undecided = false;
        for candidate in candidates.iter().rev() {
            if candidate.end <= self.rejected_up_to {
                break;
            }
            let Some(next) = candidate.next.decided() else {
                saw_undecided = true;
                continue;
            };
            last_decided = last_decided.max(candidate.end);
            if next.indent >= INDENTED_CODE_INDENT {
                continue;
            }
            let Some(prefix) = self.pending.get(..candidate.end) else {
                continue;
            };
            if (next.is_list_marker || next.indent >= LIST_CONTINUATION_INDENT)
                && prefix_ends_with_list(prefix)
            {
                continue;
            }
            let doc = parse_stream_segment(prefix);
            self.committed_source.push_str(prefix);
            self.committed.extend(doc.blocks);
            self.pending.drain(..candidate.end);
            self.rejected_up_to = 0;
            self.awaiting_lookahead = saw_undecided;
            self.tail_dirty = !self.pending.is_empty();
            if self.pending.is_empty() {
                self.cached_tail.clear();
            }
            return;
        }
        self.rejected_up_to = last_decided;
        self.awaiting_lookahead = saw_undecided;
    }
}

fn prefix_ends_with_list(prefix: &str) -> bool {
    let (shielded_md, _) = crate::math::enrich::shield_markdown_math(prefix);
    let mut depth = 0usize;
    let mut last_top_is_list = false;
    for event in Parser::new_ext(&shielded_md, STREAM_PARSER_OPTIONS) {
        match event {
            Event::Start(_) => {
                depth += 1;
            }
            Event::End(tag_end) => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    last_top_is_list = matches!(tag_end, TagEnd::List(_));
                }
            }
            _ if depth == 0 => {
                last_top_is_list = false;
            }
            _ => {}
        }
    }
    last_top_is_list
}

/// Whether a (possibly partial) content line is a list marker, once that can be known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkerStatus {
    Decided(bool),
    Undecided,
}

/// Facts about the first content line after a candidate boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NextLine {
    indent: usize,
    is_list_marker: bool,
}

/// The content following a boundary, if it is known well enough to decide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Following {
    Unknown,
    Known(NextLine),
}

impl Following {
    const fn decided(self) -> Option<NextLine> {
        match self {
            Self::Known(next) => Some(next),
            Self::Unknown => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Candidate {
    /// Byte offset just past the blank line's terminator.
    end: usize,
    next: Following,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Fence {
    marker: char,
    len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineKind {
    /// Whitespace-only complete line outside any fence or raw HTML block.
    Blank,
    /// A line that renders as content (inside fences too, since it keeps blocks open).
    Content(Following),
}

/// Measures leading indentation in columns and returns it with the byte length consumed.
fn leading_indent(line: &str) -> (usize, usize) {
    let mut columns = 0usize;
    let mut bytes = 0usize;
    for ch in line.chars() {
        match ch {
            ' ' => columns += 1,
            '\t' => columns += TAB_STOP - (columns % TAB_STOP),
            _ => break,
        }
        bytes += ch.len_utf8();
    }
    (columns, bytes)
}

fn strip_terminator(line: &str) -> &str {
    line.strip_suffix("\r\n")
        .or_else(|| line.strip_suffix('\n'))
        .unwrap_or(line)
}

/// Classifies the text after the indent as a list marker, if that is already decidable.
fn marker_status(text: &str, partial: bool) -> MarkerStatus {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return MarkerStatus::Undecided;
    };
    if BULLET_MARKERS.contains(&first) {
        return match chars.next() {
            None if partial => MarkerStatus::Undecided,
            None => MarkerStatus::Decided(true),
            Some(next) => MarkerStatus::Decided(MARKER_TERMINATORS.contains(&next)),
        };
    }
    if !first.is_ascii_digit() {
        return MarkerStatus::Decided(false);
    }
    let digits = text.chars().take_while(char::is_ascii_digit).count();
    if digits > MAX_ORDERED_MARKER_DIGITS {
        return MarkerStatus::Decided(false);
    }
    let mut rest = text.chars().skip(digits);
    match rest.next() {
        None if partial => MarkerStatus::Undecided,
        Some(delimiter) if ORDERED_DELIMITERS.contains(&delimiter) => match rest.next() {
            None if partial => MarkerStatus::Undecided,
            None => MarkerStatus::Decided(true),
            Some(next) => MarkerStatus::Decided(MARKER_TERMINATORS.contains(&next)),
        },
        None | Some(_) => MarkerStatus::Decided(false),
    }
}

fn classify_content(line: &str) -> Following {
    let complete = line.ends_with('\n');
    let (indent, indent_bytes) = leading_indent(line);
    let text = line.get(indent_bytes..).map_or("", strip_terminator);
    match marker_status(text, !complete) {
        MarkerStatus::Decided(is_list_marker) => Following::Known(NextLine {
            indent,
            is_list_marker,
        }),
        MarkerStatus::Undecided => Following::Unknown,
    }
}

/// Parses a fence marker line (after container prefixes) into its marker and run length.
fn fence_marker(line: &str) -> Option<(Fence, &str)> {
    let body = line.trim_start_matches(CONTAINER_PREFIX);
    let marker = body.chars().next().filter(|ch| *ch == '`' || *ch == '~')?;
    let len = body.chars().take_while(|ch| *ch == marker).count();
    if len < FENCE_MIN_LEN {
        return None;
    }
    let rest = body.get(marker.len_utf8() * len..).unwrap_or("");
    Some((Fence { marker, len }, rest))
}

/// A line opens a fence when its info string contains no backtick (for backtick fences).
fn opens_fence(line: &str) -> Option<Fence> {
    let (fence, rest) = fence_marker(line)?;
    if fence.marker == '`' && rest.contains('`') {
        return None;
    }
    Some(fence)
}

fn closes_fence(line: &str, open: Fence) -> bool {
    fence_marker(line).is_some_and(|(fence, rest)| {
        fence.marker == open.marker && fence.len >= open.len && rest.trim().is_empty()
    })
}

/// Returns the terminator a raw HTML block opened by this line waits for, unless the line
/// already contains it.
fn opens_raw_html(line: &str) -> Option<&'static str> {
    let (indent, indent_bytes) = leading_indent(line);
    if indent > MAX_HTML_BLOCK_INDENT {
        return None;
    }
    let lowered = line.get(indent_bytes..)?.to_ascii_lowercase();
    let close = RAW_HTML_BLOCKS
        .iter()
        .find(|(open, _)| lowered.starts_with(open))
        .map(|(_, close)| *close)
        .or_else(|| {
            let declaration = lowered.strip_prefix(HTML_DECLARATION_OPEN)?;
            let starts_with_letter = declaration
                .chars()
                .next()
                .is_some_and(|ch| ch.is_ascii_alphabetic());
            starts_with_letter.then_some(HTML_DECLARATION_CLOSE)
        })?;
    // CommonMark ends the block on the first line containing the terminator, the start line
    // included.
    let already_closed = lowered.contains(close);
    (!already_closed).then_some(close)
}

/// Scans the pending text once and returns every blank-line boundary outside fences and raw
/// HTML blocks, each paired with what follows it.
fn boundary_candidates(pending: &str) -> Vec<Candidate> {
    let mut fence: Option<Fence> = None;
    let mut raw_html: Option<&'static str> = None;
    let mut lines: Vec<(usize, LineKind)> = Vec::new();
    let mut offset = 0usize;
    for line in pending.split_inclusive('\n') {
        offset += line.len();
        let complete = line.ends_with('\n');
        if let Some(open) = fence {
            if complete && closes_fence(line, open) {
                fence = None;
            }
            lines.push((offset, LineKind::Content(Following::Unknown)));
            continue;
        }
        if let Some(close) = raw_html {
            if line.to_ascii_lowercase().contains(close) {
                raw_html = None;
            }
            lines.push((offset, LineKind::Content(Following::Unknown)));
            continue;
        }
        if strip_terminator(line).trim().is_empty() {
            if complete {
                lines.push((offset, LineKind::Blank));
            }
            continue;
        }
        if let Some(open) = opens_fence(line) {
            fence = Some(open);
        } else if let Some(close) = opens_raw_html(line) {
            raw_html = Some(close);
        }
        lines.push((offset, LineKind::Content(classify_content(line))));
    }
    let mut following = Following::Unknown;
    let mut candidates = Vec::new();
    for (end, kind) in lines.into_iter().rev() {
        match kind {
            LineKind::Content(info) => following = info,
            LineKind::Blank => candidates.push(Candidate {
                end,
                next: following,
            }),
        }
    }
    candidates.reverse();
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indentation_counts_tabs_to_the_next_stop() {
        assert_eq!(leading_indent("  x"), (2, 2));
        assert_eq!(leading_indent("\tx"), (4, 1));
        assert_eq!(leading_indent(" \tx"), (4, 2));
        assert_eq!(leading_indent("x"), (0, 0));
    }

    #[test]
    fn marker_status_covers_partial_lines() {
        assert_eq!(marker_status("- a", true), MarkerStatus::Decided(true));
        assert_eq!(marker_status("-a", true), MarkerStatus::Decided(false));
        assert_eq!(marker_status("-", true), MarkerStatus::Undecided);
        assert_eq!(marker_status("-", false), MarkerStatus::Decided(true));
        assert_eq!(marker_status("12. x", true), MarkerStatus::Decided(true));
        assert_eq!(marker_status("12.", true), MarkerStatus::Undecided);
        assert_eq!(marker_status("12.", false), MarkerStatus::Decided(true));
        assert_eq!(marker_status("12.5", true), MarkerStatus::Decided(false));
        assert_eq!(marker_status("12", true), MarkerStatus::Undecided);
        assert_eq!(marker_status("12", false), MarkerStatus::Decided(false));
        assert_eq!(
            marker_status("1234567890. x", false),
            MarkerStatus::Decided(false)
        );
        assert_eq!(marker_status("word", true), MarkerStatus::Decided(false));
        assert_eq!(marker_status("", true), MarkerStatus::Undecided);
    }

    #[test]
    fn fences_open_and_close() {
        let open = opens_fence("```rust\n").expect("opens");
        assert_eq!(
            open,
            Fence {
                marker: '`',
                len: 3
            }
        );
        assert!(closes_fence("```\n", open));
        assert!(closes_fence("````   \n", open));
        assert!(!closes_fence("``` rust\n", open));
        assert!(!closes_fence("~~~\n", open));
        assert!(opens_fence("``` a ` b\n").is_none());
        assert!(opens_fence("> ~~~\n").is_some());
        assert!(opens_fence("``\n").is_none());
    }

    #[test]
    fn raw_html_blocks_wait_for_their_terminator() {
        assert_eq!(opens_raw_html("<pre>\n"), Some("</pre>"));
        assert_eq!(opens_raw_html("<PRE class=x>\n"), Some("</pre>"));
        assert_eq!(opens_raw_html("<pre>x</pre>\n"), None);
        assert_eq!(opens_raw_html("<!-- note\n"), Some("-->"));
        assert_eq!(opens_raw_html("<!-- done -->\n"), None);
        assert_eq!(opens_raw_html("<!DOCTYPE html>\n"), None);
        assert_eq!(opens_raw_html("<!DOCTYPE\n"), Some(">"));
        assert_eq!(opens_raw_html("<div>\n"), None);
        assert_eq!(opens_raw_html("    <pre>\n"), None);
    }

    #[test]
    fn candidates_skip_fences_and_know_what_follows() {
        let text = "a\n\n```\n\ncode\n```\n\n- item\n\n  more\n\nb\n\n";
        let candidates = boundary_candidates(text);
        let ends: Vec<usize> = candidates.iter().map(|c| c.end).collect();
        assert_eq!(ends, vec![3, 18, 26, 34, 37]);
        assert_eq!(
            candidates[0].next,
            Following::Known(NextLine {
                indent: 0,
                is_list_marker: false
            })
        );
        assert_eq!(
            candidates[1].next,
            Following::Known(NextLine {
                indent: 0,
                is_list_marker: true
            })
        );
        assert_eq!(
            candidates[2].next,
            Following::Known(NextLine {
                indent: 2,
                is_list_marker: false
            })
        );
        assert_eq!(candidates[4].next, Following::Unknown);
    }

    #[test]
    fn loose_list_is_not_split() {
        let mut stream = StreamingMarkdown::new();
        stream.push("- a\n\n- b\n\npara\n\nnext");
        assert_eq!(stream.committed().len(), 2);
        assert!(matches!(stream.committed()[0], MdBlock::List { .. }));
        assert!(matches!(stream.committed()[1], MdBlock::Paragraph { .. }));
        assert_eq!(stream.pending_text(), "next");
    }

    #[test]
    fn rejected_frontier_does_not_block_later_commits() {
        let mut stream = StreamingMarkdown::new();
        stream.push("- a\n\n- b\n\n");
        assert_eq!(stream.committed().len(), 0);
        stream.push("- c\n\n");
        assert_eq!(stream.committed().len(), 0);
        stream.push("done\n\nx");
        assert_eq!(stream.committed().len(), 2);
    }

    #[test]
    fn test_l174_b1_loose_list_streaming_bounded_parses_and_exact_parity() {
        let mut full = String::new();
        let mut deltas = Vec::new();
        for idx in 0..30 {
            let chunk = format!("- loose item {idx} with `inline` text\n\n");
            full.push_str(&chunk);
            deltas.push(chunk);
        }
        let outro = "Final concluding paragraph.\n";
        full.push_str(outro);
        deltas.push(outro.to_owned());

        STREAM_FULL_PARSE_COUNT.with(|c| c.set(0));
        let mut stream = StreamingMarkdown::new();
        for delta in &deltas {
            stream.push(delta);
        }
        let doc = stream.finish();
        let parse_calls = STREAM_FULL_PARSE_COUNT.with(std::cell::Cell::get);

        assert!(
            parse_calls <= 2,
            "30-item loose list must execute <= 2 full parse calls, got {parse_calls}"
        );
        assert_eq!(doc, parse(&full));
    }

    #[test]
    fn test_l180_f_streaming_view_borrows_committed_without_clone_or_reparse() {
        let mut stream = StreamingMarkdown::new();
        stream.push("# Heading\n\nFirst paragraph with $x^2 + 1$.\n\n");
        stream.push("Second paragraph.\n\n```rust\nlet x = 42;");

        let committed_ptr = stream.committed().as_ptr();
        let committed_len = stream.committed().len();
        assert_eq!(committed_len, 3);

        STREAM_FULL_PARSE_COUNT.with(|c| c.set(0));
        let view1 = stream.snapshot_cached_view();
        assert_eq!(view1.committed_blocks().as_ptr(), committed_ptr);
        assert_eq!(view1.committed_blocks().len(), committed_len);
        assert_eq!(view1.tail_blocks().len(), 1);
        assert_eq!(STREAM_FULL_PARSE_COUNT.with(std::cell::Cell::get), 1);

        let view_json = serde_json::to_string(&view1).expect("serialize StreamingMarkdownView");
        let owned_doc = stream.snapshot();
        let doc_json = serde_json::to_string(&owned_doc).expect("serialize MdDocument");
        assert_eq!(view_json, doc_json);

        // Unchanged tick reuses cached_tail with zero additional parses.
        STREAM_FULL_PARSE_COUNT.with(|c| c.set(0));
        let view2 = stream.snapshot_cached_view();
        assert_eq!(STREAM_FULL_PARSE_COUNT.with(std::cell::Cell::get), 0);
        assert_eq!(view2.committed_blocks().as_ptr(), committed_ptr);

        // Appending a new token inside the open code block keeps committed borrowed and
        // reparses only the short pending tail.
        stream.push("\n```\n\nTrailing tail");
        let newly_committed = stream.committed_since(committed_len);
        assert_eq!(newly_committed.len(), 1);
        assert!(matches!(newly_committed[0], MdBlock::CodeBlock { .. }));

        let enriched_json = crate::serialize_markdown_streaming_enriched(
            "# Title\n\nBody paragraph.\n\nIn-progress **bold**",
        )
        .expect("serialize_markdown_streaming_enriched");
        let enriched_doc = crate::parse_markdown_streaming_enriched(
            "# Title\n\nBody paragraph.\n\nIn-progress **bold**",
        );
        assert_eq!(
            enriched_json,
            serde_json::to_string(&enriched_doc).expect("serialize enriched doc")
        );
    }
}
