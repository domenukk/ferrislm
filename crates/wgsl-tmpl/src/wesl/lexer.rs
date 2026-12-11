//! WESL body lexer, directive-boundary event stream, and token-level header helpers.

use super::{ATTR_ELIF, ATTR_ELSE, ATTR_IF, KW_PRIVATE, KW_PUBLIC};
use crate::{
    comment::{CommentState, is_wgsl_blankspace},
    directive::Directive,
    names::{is_identifier_char, is_identifier_start},
};

/// One lexed token from non-comment, non-directive shader body code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Token<'a> {
    pub(super) kind: TokenKind<'a>,
    pub(super) line: usize,
}

/// Token categories relevant to WESL static validation and import parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TokenKind<'a> {
    Ident(&'a str),
    At,
    ColonColon,
    Colon,
    Semi,
    Comma,
    OpenBrace,
    CloseBrace,
    OpenParen,
    CloseParen,
    LessThan,
    GreaterThan,
    Bang,
    AndAnd,
    OrOr,
    Dot,
    Other(&'a str),
}

impl<'a> TokenKind<'a> {
    pub(super) const fn display_str(self) -> &'a str {
        match self {
            Self::Ident(s) | Self::Other(s) => s,
            Self::At => "@",
            Self::ColonColon => "::",
            Self::Colon => ":",
            Self::Semi => ";",
            Self::Comma => ",",
            Self::OpenBrace => "{",
            Self::CloseBrace => "}",
            Self::OpenParen => "(",
            Self::CloseParen => ")",
            Self::LessThan => "<",
            Self::GreaterThan => ">",
            Self::Bang => "!",
            Self::AndAnd => "&&",
            Self::OrOr => "||",
            Self::Dot => ".",
        }
    }
}

/// Internal event stream combining lexed tokens with template-directive control boundaries.
#[derive(Debug)]
pub(super) enum StreamEvent<'a> {
    Token(Token<'a>),
    DirectiveOpen { is_match: bool, line: usize },
    DirectiveArmReset { is_else_or_case: bool, line: usize },
    DirectiveClose { line: usize },
    DirectiveInclude { line: usize },
    DirectiveNonEmitting,
}

/// Returns `true` if `text` (such as a `struct` header or struct member prefix) carries a
/// WESL `@if`, `@elif`, or `@else` attribute.
#[must_use]
pub(crate) fn has_wesl_condcomp_attr(text: &str) -> bool {
    let mut tokens = Vec::new();
    lex_segment_tokens(text, 1, &mut tokens);
    let mut idx = 0_usize;
    while let Some(tok) = tokens.get(idx) {
        if tok.kind == TokenKind::At
            && let Some(next) = tokens.get(idx.saturating_add(1))
            && let TokenKind::Ident(name) = next.kind
            && matches!(name, ATTR_IF | ATTR_ELIF | ATTR_ELSE)
        {
            return true;
        }
        idx = idx.saturating_add(1);
    }
    false
}

/// Strips leading `@attribute(...)` annotations and optional `public` / `private` visibility
/// modifiers from a comment-free WGSL/WESL item slice.
#[must_use]
pub(crate) fn strip_leading_attrs_and_visibility(item: &str) -> &str {
    let mut s = item.trim_start();
    while let Some(after_at) = s.strip_prefix('@') {
        let after_at = after_at.trim_start();
        let ident_len = after_at
            .find(|c: char| !is_identifier_char(c))
            .unwrap_or(after_at.len());
        if ident_len == 0 {
            break;
        }
        let after_name = after_at.get(ident_len..).unwrap_or("").trim_start();
        if after_name.starts_with('(') {
            let Some(close_idx) = find_balanced_paren_end(after_name) else {
                break;
            };
            s = after_name.get(close_idx..).unwrap_or("").trim_start();
        } else {
            s = after_name;
        }
    }
    if let Some(rest) =
        strip_keyword_boundary(s, KW_PUBLIC).or_else(|| strip_keyword_boundary(s, KW_PRIVATE))
    {
        return rest.trim_start();
    }
    s
}

/// Strips `keyword` when followed by whitespace or non-identifier punctuation (`{`, `(`, `<`, `;`).
#[must_use]
pub(crate) fn strip_keyword_boundary<'a>(text: &'a str, keyword: &str) -> Option<&'a str> {
    let rest = text.strip_prefix(keyword)?;
    if rest.chars().next().is_some_and(is_identifier_char) {
        return None;
    }
    Some(rest.trim_start())
}

/// Finds the byte index immediately after the closing `)` of `text` starting with `(`.
#[must_use]
pub(crate) fn find_balanced_paren_end(text: &str) -> Option<usize> {
    if !text.starts_with('(') {
        return None;
    }
    let mut depth = 0_usize;
    for (idx, ch) in text.char_indices() {
        if ch == '(' {
            depth = depth.saturating_add(1);
        } else if ch == ')' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(idx.saturating_add(1));
            }
        }
    }
    None
}

/// Lexes non-comment code segments after `end_line` while preserving template-directive
/// control boundaries so `brace_depth` and conditional-chain state stay exact across branches.
pub(super) fn lex_body_tokens(source: &str, end_line: usize) -> Vec<StreamEvent<'_>> {
    let mut events = Vec::new();
    let mut comments = CommentState::new();
    let mut line_tokens = Vec::new();

    for (index, line) in source.lines().enumerate().skip(end_line) {
        let line_no = index.saturating_add(1);
        if !comments.in_block_comment()
            && let Some(parsed) = Directive::parse(line)
        {
            match parsed {
                Ok(Directive::If(_) | Directive::MatchInline { .. }) => {
                    events.push(StreamEvent::DirectiveOpen {
                        is_match: false,
                        line: line_no,
                    });
                }
                Ok(Directive::Match(_)) => {
                    events.push(StreamEvent::DirectiveOpen {
                        is_match: true,
                        line: line_no,
                    });
                }
                Ok(Directive::Elif(_)) => events.push(StreamEvent::DirectiveArmReset {
                    is_else_or_case: false,
                    line: line_no,
                }),
                Ok(Directive::Else | Directive::Case { .. }) => {
                    events.push(StreamEvent::DirectiveArmReset {
                        is_else_or_case: true,
                        line: line_no,
                    });
                }
                Ok(Directive::Endif | Directive::EndMatch) => {
                    events.push(StreamEvent::DirectiveClose { line: line_no });
                }
                Ok(Directive::Include { .. }) => {
                    events.push(StreamEvent::DirectiveInclude { line: line_no });
                }
                Ok(Directive::Assert { .. } | Directive::Panic(_)) => {
                    events.push(StreamEvent::DirectiveNonEmitting);
                }
                Err(err) => {
                    tracing::debug!(
                        line = line_no,
                        error = ?err,
                        "deferring malformed directive diagnosis to template walk pass"
                    );
                    events.push(StreamEvent::DirectiveNonEmitting);
                }
            }
            continue;
        }
        line_tokens.clear();
        comments.for_each_code_segment(line, |seg| {
            lex_segment_tokens(seg, line_no, &mut line_tokens);
        });
        for tok in &line_tokens {
            events.push(StreamEvent::Token(tok.clone()));
        }
    }

    events
}

/// Tokenizes a single comment-free code slice onto `out`.
pub(super) fn lex_segment_tokens<'a>(seg: &'a str, line: usize, out: &mut Vec<Token<'a>>) {
    let bytes = seg.as_bytes();
    let mut idx = 0_usize;

    while let Some(tail) = seg.get(idx..) {
        let Some(ch) = tail.chars().next() else {
            break;
        };
        if is_wgsl_blankspace(ch) {
            idx = idx.saturating_add(ch.len_utf8());
            continue;
        }
        if is_identifier_start(ch) {
            let start = idx;
            idx = idx.saturating_add(ch.len_utf8());
            while let Some(next_ch) = seg.get(idx..).and_then(|s| s.chars().next())
                && is_identifier_char(next_ch)
            {
                idx = idx.saturating_add(next_ch.len_utf8());
            }
            if let Some(ident) = seg.get(start..idx) {
                out.push(Token {
                    kind: TokenKind::Ident(ident),
                    line,
                });
            }
            continue;
        }
        let Some(&b) = bytes.get(idx) else {
            break;
        };
        if let Some((two_kind, step)) = match_two_char_operator(seg, idx) {
            out.push(Token {
                kind: two_kind,
                line,
            });
            idx = idx.saturating_add(step);
            continue;
        }
        if let Some(kind) = match_single_char_token(bytes, idx, b) {
            out.push(Token { kind, line });
            idx = idx.saturating_add(1);
            continue;
        }
        idx = lex_other_token(seg, bytes, idx, b, line, out);
    }
}

fn match_two_char_operator(seg: &str, idx: usize) -> Option<(TokenKind<'_>, usize)> {
    match seg.get(idx..idx.saturating_add(2)) {
        Some("::") => Some((TokenKind::ColonColon, 2)),
        Some("&&") => Some((TokenKind::AndAnd, 2)),
        Some("||") => Some((TokenKind::OrOr, 2)),
        Some("->") => Some((TokenKind::Other("->"), 2)),
        Some("<<") => {
            if seg.get(idx..idx.saturating_add(3)) == Some("<<=") {
                Some((TokenKind::Other("<<="), 3))
            } else {
                Some((TokenKind::Other("<<"), 2))
            }
        }
        Some(">>") => {
            if seg.get(idx..idx.saturating_add(3)) == Some(">>=") {
                Some((TokenKind::Other(">>="), 3))
            } else {
                Some((TokenKind::Other(">>"), 2))
            }
        }
        _ => None,
    }
}

fn match_single_char_token<'a>(bytes: &[u8], idx: usize, b: u8) -> Option<TokenKind<'a>> {
    match b {
        b'@' => Some(TokenKind::At),
        b':' => Some(TokenKind::Colon),
        b';' => Some(TokenKind::Semi),
        b',' => Some(TokenKind::Comma),
        b'{' => Some(TokenKind::OpenBrace),
        b'}' => Some(TokenKind::CloseBrace),
        b'(' => Some(TokenKind::OpenParen),
        b')' => Some(TokenKind::CloseParen),
        b'<' => (bytes.get(idx.saturating_add(1)) != Some(&b'=')).then_some(TokenKind::LessThan),
        b'>' => (bytes.get(idx.saturating_add(1)) != Some(&b'=')).then_some(TokenKind::GreaterThan),
        b'!' => (bytes.get(idx.saturating_add(1)) != Some(&b'=')).then_some(TokenKind::Bang),
        b'.' => (!bytes
            .get(idx.saturating_add(1))
            .is_some_and(u8::is_ascii_digit))
        .then_some(TokenKind::Dot),
        _ => None,
    }
}

fn lex_other_token<'a>(
    seg: &'a str,
    bytes: &[u8],
    start: usize,
    b: u8,
    line: usize,
    out: &mut Vec<Token<'a>>,
) -> usize {
    let mut idx = start;
    if b.is_ascii_digit() || b == b'.' {
        idx = idx.saturating_add(1);
        while let Some(&nb) = bytes.get(idx)
            && (nb.is_ascii_alphanumeric()
                || nb == b'_'
                || nb == b'.'
                || ((nb == b'+' || nb == b'-')
                    && matches!(
                        bytes.get(idx.saturating_sub(1)),
                        Some(b'e' | b'E' | b'p' | b'P')
                    )))
        {
            idx = idx.saturating_add(1);
        }
    } else {
        let char_len = seg
            .get(idx..)
            .and_then(|s| s.chars().next())
            .map_or(1, char::len_utf8);
        idx = idx.saturating_add(char_len);
        if matches!(
            b,
            b'=' | b'!' | b'<' | b'>' | b'-' | b'+' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^'
        ) && bytes.get(idx) == Some(&b'=')
        {
            idx = idx.saturating_add(1);
        }
    }
    if let Some(other) = seg.get(start..idx) {
        out.push(Token {
            kind: TokenKind::Other(other),
            line,
        });
    }
    idx
}

/// Next token index skipping non-token directive events when reading inside an `@attr(...)`
/// or `import ...;` construct.
pub(super) fn next_token_index<'e, 's>(
    events: &'e [StreamEvent<'s>],
    mut from: usize,
) -> Option<(usize, &'e Token<'s>)> {
    while let Some(ev) = events.get(from) {
        if let StreamEvent::Token(tok) = ev {
            return Some((from, tok));
        }
        from = from.saturating_add(1);
    }
    None
}
