//! Typed errors for the fallible parts of the crate.
//!
//! Markdown parsing itself is infallible. The syntect-backed highlighter, however, exposes
//! fallible APIs (grammar interpretation, scope stack operations) and those failures are
//! surfaced here so callers can log them instead of silently receiving unstyled text.

use syntect::parsing::{ParsingError, ScopeError};

/// Errors raised while syntax-highlighting a code block.
#[derive(Debug, thiserror::Error)]
pub enum MarkdownError {
    /// A prefix in the built-in scope→token table is not a valid syntect scope selector.
    ///
    /// This is a programming error in this crate; it is reported instead of unwrapped so the
    /// renderer keeps working (with plain spans) if it ever happens.
    #[error("scope prefix {prefix:?} in the token table is not a valid syntect scope: {reason}")]
    ScopeTable {
        /// The offending table entry.
        prefix: &'static str,
        /// syntect's parse error rendered as text.
        reason: String,
    },
    /// syntect failed to interpret a grammar on one line of a code block.
    #[error("syntect could not parse line {line_index} of a `{language}` block: {source}")]
    HighlightLine {
        /// Fence token of the block.
        language: String,
        /// Zero-based line index within the block.
        line_index: usize,
        /// The underlying syntect error.
        #[source]
        source: ParsingError,
    },
    /// A scope stack operation emitted by syntect could not be applied.
    #[error("scope stack operation failed on line {line_index} of a `{language}` block: {source}")]
    ScopeStack {
        /// Fence token of the block.
        language: String,
        /// Zero-based line index within the block.
        line_index: usize,
        /// The underlying syntect error.
        #[source]
        source: ScopeError,
    },
    /// syntect reported a token boundary that is not a char boundary of the line.
    #[error(
        "token boundary {start}..{end} on line {line_index} of a `{language}` block is not on a char boundary"
    )]
    SpanBounds {
        /// Fence token of the block.
        language: String,
        /// Zero-based line index within the block.
        line_index: usize,
        /// Reported start byte.
        start: usize,
        /// Reported end byte.
        end: usize,
    },
}
