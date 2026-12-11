//! syntect-backed syntax highlighting producing [`TokenKind`] spans.
//!
//! The bundled Sublime syntax set is loaded once ([`syntax_set`]). Fence info tokens are
//! resolved to a syntax by extension or name ([`resolve_syntax`]); tokens without a grammar
//! (e.g. `wgsl`, `toml`) highlight as [`TokenKind::Plain`] while the [`CodeLanguage::Named`]
//! label is preserved so the fallback is visible rather than silent.

mod cache;
mod scopes;

use std::sync::LazyLock;

pub use cache::{HIGHLIGHT_CACHE_CAPACITY, HighlightCacheStats, highlight_cache_stats};
use syntect::parsing::{ParseState, ScopeStack, ScopeStackOp, SyntaxReference, SyntaxSet};

use crate::{
    ast::{CodeLanguage, HighlightSpan, HighlightedLine, TokenKind},
    error::MarkdownError,
};

/// Fence tokens that explicitly request no highlighting.
pub const PLAIN_FENCE_TOKENS: &[&str] = &["text", "txt", "plain", "plaintext", "none"];

/// Fence tokens mapped to candidate syntax tokens tried in order.
///
/// Covers names that differ from both the syntax name and its file extensions. Later candidates
/// are deliberate approximations (e.g. TypeScript highlighted by the JavaScript grammar when the
/// set has no TypeScript syntax).
pub const FENCE_ALIASES: &[(&str, &[&str])] = &[
    ("shell", &["sh"]),
    ("console", &["sh"]),
    ("shellsession", &["sh"]),
    ("zsh", &["sh"]),
    ("bash", &["bash", "sh"]),
    ("c++", &["cpp"]),
    ("hpp", &["cpp"]),
    ("csharp", &["cs"]),
    ("c#", &["cs"]),
    ("jsx", &["js"]),
    ("javascript", &["js"]),
    ("typescript", &["ts", "js"]),
    ("ts", &["ts", "js"]),
    ("tsx", &["tsx", "ts", "js"]),
    ("mjs", &["js"]),
    ("cjs", &["js"]),
    ("jsonc", &["json"]),
    ("json5", &["json"]),
    ("yml", &["yaml"]),
    ("markdown", &["md"]),
    ("golang", &["go"]),
    ("objective-c", &["objc", "m"]),
    ("objc", &["objc", "m"]),
    ("py3", &["py"]),
    ("python3", &["py"]),
    ("rb", &["ruby", "rb"]),
    ("dockerfile", &["docker"]),
    ("make", &["makefile"]),
    ("mk", &["makefile"]),
    ("patch", &["diff"]),
    ("htm", &["html"]),
    ("xhtml", &["html"]),
    ("tex", &["latex", "tex"]),
];

static SYNTAX_SET: LazyLock<SyntaxSet> = LazyLock::new(SyntaxSet::load_defaults_newlines);

/// The bundled syntax set (loaded on first use).
#[must_use]
pub fn syntax_set() -> &'static SyntaxSet {
    &SYNTAX_SET
}

/// Resolves a fence info token to a syntax definition, if the bundled set has one.
///
/// Matching is case-insensitive, first by file extension then by syntax name (syntect's
/// `find_syntax_by_token`), after applying [`FENCE_ALIASES`]. Tokens listed in
/// [`PLAIN_FENCE_TOKENS`] resolve to `None`.
#[must_use]
pub fn resolve_syntax(token: &str) -> Option<&'static SyntaxReference> {
    let lowered = token.trim().to_ascii_lowercase();
    if lowered.is_empty() || PLAIN_FENCE_TOKENS.contains(&lowered.as_str()) {
        return None;
    }
    let set = syntax_set();
    let aliases = FENCE_ALIASES
        .iter()
        .find(|(alias, _)| *alias == lowered)
        .map(|(_, candidates)| *candidates);
    match aliases {
        Some(candidates) => candidates
            .iter()
            .find_map(|candidate| set.find_syntax_by_token(candidate)),
        None => set.find_syntax_by_token(&lowered),
    }
}

/// Splits code into lines keeping the terminator on each line (syntect's newline grammars
/// expect it). The final line may lack a terminator.
fn lines_with_endings(code: &str) -> impl Iterator<Item = &str> {
    code.split_inclusive('\n')
}

/// Strips one trailing line terminator (`\n` or `\r\n`).
fn strip_terminator(line: &str) -> &str {
    line.strip_suffix("\r\n")
        .or_else(|| line.strip_suffix('\n'))
        .unwrap_or(line)
}

/// Produces unstyled lines for `code` (used for unknown languages and as the error fallback).
#[must_use]
pub fn plain_lines(code: &str) -> Vec<HighlightedLine> {
    lines_with_endings(code)
        .map(|line| {
            let text = strip_terminator(line);
            if text.is_empty() {
                HighlightedLine::default()
            } else {
                HighlightedLine {
                    spans: vec![HighlightSpan::new(TokenKind::Plain, text.to_owned())],
                }
            }
        })
        .collect()
}

/// Appends `text` with `kind`, merging into the previous span when the kind matches.
fn push_span(spans: &mut Vec<HighlightSpan>, kind: TokenKind, text: &str) {
    if text.is_empty() {
        return;
    }
    match spans.last_mut() {
        Some(last) if last.kind == kind => last.text.push_str(text),
        _ => spans.push(HighlightSpan::new(kind, text.to_owned())),
    }
}

/// Removes the line terminator from the last span of a line, dropping it if it becomes empty.
fn trim_line_terminator(spans: &mut Vec<HighlightSpan>) {
    let Some(last) = spans.last_mut() else {
        return;
    };
    let trimmed_len = strip_terminator(&last.text).len();
    last.text.truncate(trimmed_len);
    if last.text.is_empty() {
        spans.pop();
    }
}

struct LineHighlighter<'a> {
    language: &'a str,
    syntax_set: &'static SyntaxSet,
    parse_state: ParseState,
    scope_stack: ScopeStack,
}

impl LineHighlighter<'_> {
    fn highlight_line(
        &mut self,
        line_index: usize,
        line: &str,
    ) -> Result<HighlightedLine, MarkdownError> {
        let ops = self
            .parse_state
            .parse_line(line, self.syntax_set)
            .map_err(|source| MarkdownError::HighlightLine {
                language: self.language.to_owned(),
                line_index,
                source,
            })?;
        let table = scopes::scope_table();
        let mut spans = Vec::new();
        let mut cursor = 0usize;
        for (offset, op) in &ops {
            if *offset > cursor {
                let text = self.slice(line, line_index, cursor, *offset)?;
                let kind = table.classify(self.scope_stack.as_slice(), text);
                push_span(&mut spans, kind, text);
                cursor = *offset;
            }
            self.apply(op, line_index)?;
        }
        if cursor < line.len() {
            let text = self.slice(line, line_index, cursor, line.len())?;
            let kind = table.classify(self.scope_stack.as_slice(), text);
            push_span(&mut spans, kind, text);
        }
        trim_line_terminator(&mut spans);
        Ok(HighlightedLine { spans })
    }

    fn apply(&mut self, op: &ScopeStackOp, line_index: usize) -> Result<(), MarkdownError> {
        self.scope_stack
            .apply(op)
            .map_err(|source| MarkdownError::ScopeStack {
                language: self.language.to_owned(),
                line_index,
                source,
            })
    }

    fn slice<'l>(
        &self,
        line: &'l str,
        line_index: usize,
        start: usize,
        end: usize,
    ) -> Result<&'l str, MarkdownError> {
        line.get(start..end)
            .ok_or_else(|| MarkdownError::SpanBounds {
                language: self.language.to_owned(),
                line_index,
                start,
                end,
            })
    }
}

/// Highlights `code` with the grammar selected by `language`, bypassing the cache.
///
/// Unknown languages and [`CodeLanguage::Plain`] return [`plain_lines`].
///
/// # Errors
///
/// Returns [`MarkdownError`] when syntect fails to interpret the grammar on a line, when a scope
/// stack operation cannot be applied, or when the built-in scope table failed to compile.
pub fn highlight(
    language: &CodeLanguage,
    code: &str,
) -> Result<Vec<HighlightedLine>, MarkdownError> {
    let CodeLanguage::Named(token) = language else {
        return Ok(plain_lines(code));
    };
    let Some(syntax) = resolve_syntax(token) else {
        return Ok(plain_lines(code));
    };
    let table = scopes::scope_table();
    if let Some((prefix, reason)) = table.invalid.first() {
        return Err(MarkdownError::ScopeTable {
            prefix,
            reason: reason.clone(),
        });
    }
    let mut highlighter = LineHighlighter {
        language: token,
        syntax_set: syntax_set(),
        parse_state: ParseState::new(syntax),
        scope_stack: ScopeStack::new(),
    };
    lines_with_endings(code)
        .enumerate()
        .map(|(index, line)| highlighter.highlight_line(index, line))
        .collect()
}

/// Highlights `code` through the process-wide LRU cache.
///
/// Highlighter failures are logged at `warn` level and the block degrades to [`plain_lines`]
/// so the user's text is always shown; the failure is never hidden from logs.
#[must_use]
pub fn highlight_cached(language: &CodeLanguage, code: &str) -> Vec<HighlightedLine> {
    cache::get_or_insert_with(language, code, || match highlight(language, code) {
        Ok(lines) => lines,
        Err(error) => {
            tracing::warn!(%error, ?language, "syntax highlighting failed; showing block as plain text");
            plain_lines(code)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(token: &str) -> CodeLanguage {
        CodeLanguage::Named(token.to_owned())
    }

    fn joined(lines: &[HighlightedLine]) -> String {
        lines
            .iter()
            .map(HighlightedLine::text)
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn plain_lines_preserve_text_and_blank_lines() {
        let lines = plain_lines("a\n\nb\n");
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[1].spans.len(), 0);
        assert_eq!(joined(&lines), "a\n\nb");
    }

    #[test]
    fn strip_terminator_handles_crlf() {
        assert_eq!(strip_terminator("x\r\n"), "x");
        assert_eq!(strip_terminator("x\n"), "x");
        assert_eq!(strip_terminator("x"), "x");
    }

    #[test]
    fn push_span_merges_equal_kinds() {
        let mut spans = Vec::new();
        push_span(&mut spans, TokenKind::Plain, "a");
        push_span(&mut spans, TokenKind::Plain, "b");
        push_span(&mut spans, TokenKind::Keyword, "");
        push_span(&mut spans, TokenKind::Keyword, "fn");
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].text, "ab");
    }

    #[test]
    fn known_tokens_resolve_and_unknown_do_not() {
        for token in [
            "rust", "rs", "py", "python", "sh", "bash", "js", "json", "c", "cpp", "go", "java",
            "html", "css", "sql", "yaml", "yml", "md", "h",
        ] {
            assert!(
                resolve_syntax(token).is_some(),
                "expected a syntax for {token}"
            );
        }
        assert!(resolve_syntax("wgsl").is_none());
        assert!(resolve_syntax("text").is_none());
        assert!(resolve_syntax("").is_none());
    }

    #[test]
    fn highlight_preserves_text_byte_for_byte() {
        let code = "fn main() {\n    let s = \"hi\\n\"; // c\n\n    42\n}\n";
        let lines = highlight(&named("rust"), code).expect("rust highlights");
        assert_eq!(joined(&lines), code.trim_end_matches('\n'));
        assert_eq!(lines[2].spans.len(), 0);
    }

    #[test]
    fn unknown_language_is_plain_and_cached() {
        let code = "@vertex fn vs() -> @builtin(position) vec4<f32> { }";
        let lines = highlight_cached(&named("wgsl"), code);
        assert!(
            lines
                .iter()
                .all(|line| line.spans.iter().all(|s| s.kind == TokenKind::Plain))
        );
        assert_eq!(joined(&lines), code);
    }
}
