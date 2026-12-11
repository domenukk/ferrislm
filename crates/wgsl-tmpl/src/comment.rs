//! Lexical WGSL comment stripping with nested `/* ... */` block-comment tracking.
//!
//! WGSL defines two comment forms (§2.3): line comments (`//` to end of line) and block
//! comments (`/* ... */`), which nest arbitrarily (`/* outer /* inner */ outer */`).
//! WGSL has no string literals, so comment delimiters outside an existing comment always
//! open a comment.
//!
//! [`CommentState`] tracks block-comment nesting depth across lines and yields only the
//! non-comment code segments of each line to both [`crate::header`] (so an identifier
//! mentioned inside `//` or `/* ... */` never satisfies the unused-declaration check) and
//! [`crate::synth`] (so prologue splicing and `enable f16;` detection ignore commented-out
//! directives).

use core::ops::Range;

/// Opens a WGSL line comment; everything after it on the same line is prose when not in a
/// block comment.
const LINE_COMMENT: &str = "//";

/// Opens a WGSL block comment, incrementing nesting depth.
const BLOCK_OPEN: &str = "/*";

/// Closes one level of WGSL block comment, decrementing nesting depth.
const BLOCK_CLOSE: &str = "*/";

/// Returns `true` if `c` is a W3C WGSL §2.2 line-break code point (`LF`, `VT`, `FF`, `CR`, `NEL`, `LS`, `PS`).
#[must_use]
pub(crate) const fn is_wgsl_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r' | '\u{000B}' | '\u{000C}' | '\u{0085}' | '\u{2028}' | '\u{2029}'
    )
}

/// Returns `true` if `c` is a W3C WGSL §2.2 blankspace code point (including LRM `\u{200E}` and RLM `\u{200F}`).
#[must_use]
pub(crate) const fn is_wgsl_blankspace(c: char) -> bool {
    matches!(
        c,
        ' ' | '\t'
            | '\n'
            | '\u{000B}'
            | '\u{000C}'
            | '\r'
            | '\u{0085}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// Returns the byte offset inside `after_slashes` immediately after the first W3C WGSL §2.2
/// line break (treating `\r\n` as a single break), or `None` if the comment runs to the end of `after_slashes`.
fn find_after_wgsl_line_break(after_slashes: &str) -> Option<usize> {
    for (idx, ch) in after_slashes.char_indices() {
        if is_wgsl_line_break(ch) {
            let next = idx.saturating_add(ch.len_utf8());
            if ch == '\r'
                && after_slashes
                    .get(next..)
                    .is_some_and(|t| t.starts_with('\n'))
            {
                return Some(next.saturating_add(1));
            }
            return Some(next);
        }
    }
    None
}

/// Tracks nested `/* ... */` block-comment depth across source lines.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CommentState {
    /// Current nesting depth of open `/* ... */` block comments (`0` when in code).
    depth: usize,
}

impl CommentState {
    /// Starts in code outside any block comment.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self { depth: 0 }
    }

    /// Returns `true` when currently inside an unclosed `/* ... */` block comment.
    #[must_use]
    pub(crate) const fn in_block_comment(self) -> bool {
        self.depth > 0
    }

    /// Calls `visit` with the byte range of each non-empty code segment of `line` that lies
    /// outside both `//` line comments and nested `/* ... */` block comments, updating
    /// `self`'s nesting depth for subsequent lines.
    pub(crate) fn for_each_code_span(&mut self, line: &str, mut visit: impl FnMut(Range<usize>)) {
        let mut cursor = 0_usize;
        while let Some(rest) = line.get(cursor..) {
            if rest.is_empty() {
                break;
            }
            if self.depth == 0 {
                let next_line = rest.find(LINE_COMMENT);
                let next_block = rest.find(BLOCK_OPEN);
                match (next_line, next_block) {
                    (None, None) => {
                        visit(cursor..line.len());
                        break;
                    }
                    (Some(line_pos), None) => {
                        if line_pos > 0 {
                            visit(cursor..cursor.saturating_add(line_pos));
                        }
                        let comment_start = line_pos.saturating_add(LINE_COMMENT.len());
                        if let Some(after_slashes) = rest.get(comment_start..)
                            && let Some(resume_rel) = find_after_wgsl_line_break(after_slashes)
                        {
                            cursor = cursor
                                .saturating_add(comment_start)
                                .saturating_add(resume_rel);
                        } else {
                            break;
                        }
                    }
                    (Some(line_pos), Some(block_pos)) if line_pos < block_pos => {
                        if line_pos > 0 {
                            visit(cursor..cursor.saturating_add(line_pos));
                        }
                        let comment_start = line_pos.saturating_add(LINE_COMMENT.len());
                        if let Some(after_slashes) = rest.get(comment_start..)
                            && let Some(resume_rel) = find_after_wgsl_line_break(after_slashes)
                        {
                            cursor = cursor
                                .saturating_add(comment_start)
                                .saturating_add(resume_rel);
                        } else {
                            break;
                        }
                    }
                    (_, Some(block_pos)) => {
                        if block_pos > 0 {
                            visit(cursor..cursor.saturating_add(block_pos));
                        }
                        self.depth = 1;
                        cursor = cursor
                            .saturating_add(block_pos)
                            .saturating_add(BLOCK_OPEN.len());
                    }
                }
            } else {
                let next_open = rest.find(BLOCK_OPEN);
                let next_close = rest.find(BLOCK_CLOSE);
                match (next_open, next_close) {
                    (None, None) => break,
                    (Some(open_pos), None) => {
                        self.depth = self.depth.saturating_add(1);
                        cursor = cursor
                            .saturating_add(open_pos)
                            .saturating_add(BLOCK_OPEN.len());
                    }
                    (Some(open_pos), Some(close_pos)) if open_pos < close_pos => {
                        self.depth = self.depth.saturating_add(1);
                        cursor = cursor
                            .saturating_add(open_pos)
                            .saturating_add(BLOCK_OPEN.len());
                    }
                    (_, Some(close_pos)) => {
                        self.depth = self.depth.saturating_sub(1);
                        cursor = cursor
                            .saturating_add(close_pos)
                            .saturating_add(BLOCK_CLOSE.len());
                    }
                }
            }
        }
    }

    /// Calls `visit` with each non-empty code segment of `line` that lies outside both
    /// `//` line comments and nested `/* ... */` block comments, updating `self`'s
    /// nesting depth for subsequent lines.
    pub(crate) fn for_each_code_segment<'a>(
        &mut self,
        line: &'a str,
        mut visit: impl FnMut(&'a str),
    ) {
        self.for_each_code_span(line, |span| {
            if let Some(code) = line.get(span)
                && !code.is_empty()
            {
                visit(code);
            }
        });
    }

    /// Advances nested `/* ... */` block-comment depth across `line` without inspecting code segments.
    pub(crate) fn advance(&mut self, line: &str) {
        let mut seen = 0_usize;
        self.for_each_code_span(line, |span| {
            seen = seen.saturating_add(span.len());
        });
        debug_assert!(seen <= line.len());
    }
}

#[cfg(test)]
mod tests {
    use super::CommentState;

    fn collect_segments(lines: &[&str]) -> Vec<String> {
        let mut state = CommentState::new();
        let mut out = Vec::new();
        for &line in lines {
            state.for_each_code_segment(line, |seg| out.push(seg.to_owned()));
        }
        out
    }

    #[test]
    fn strips_line_and_inline_block_comments() {
        assert_eq!(
            collect_segments(&["const A: /* hidden */ u32 = WORKGROUP_SIZE; // trailing"]),
            ["const A: ", " u32 = WORKGROUP_SIZE; "]
        );
    }

    #[test]
    fn tracks_nested_block_comments_across_lines() {
        let lines = [
            "/* outer comment",
            "   /* inner comment */",
            "   WORKGROUP_SIZE is still inside outer comment */ const X: u32 = 1u;",
        ];
        assert_eq!(collect_segments(&lines), [" const X: u32 = 1u;"]);
    }

    #[test]
    fn line_comments_ignore_block_openers_and_blocks_ignore_line_openers() {
        let lines = [
            "let a = 1; // /* does not open a block",
            "let b = 2; /* // does not eat closer */ let c = 3;",
        ];
        assert_eq!(
            collect_segments(&lines),
            ["let a = 1; ", "let b = 2; ", " let c = 3;"]
        );
    }
}
