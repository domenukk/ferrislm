//! WESL `@if` / `@elif` / `@else` conditional-translation attribute and expression validator.

use super::{
    ATTR_ELIF, ATTR_ELSE, ATTR_IF,
    keywords::{FORBIDDEN_FEATURE_KEYWORDS, WGSL_RESERVED_WORDS},
    lexer::{StreamEvent, Token, TokenKind, next_token_index},
};
use crate::{
    error::{Error, ErrorKind, Result},
    header::Header,
};

/// Boolean literal `true`.
const LIT_TRUE: &str = "true";
/// Boolean literal `false`.
const LIT_FALSE: &str = "false";
/// Maximum nested `(...)` / `!` recursion depth inside a WESL `@if(...)` expression.
const MAX_COND_EXPR_DEPTH: usize = 64;

/// Kind of WESL conditional-translation attribute annotating a syntax item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CondAttrKind {
    If,
    Elif,
    Else,
}

impl CondAttrKind {
    pub(super) const fn attr_spelling(self) -> &'static str {
        match self {
            Self::If => "@if",
            Self::Elif => "@elif",
            Self::Else => "@else",
        }
    }
}

/// Validates an `@attribute` starting at `at_idx`, returning `(Some(CondAttrKind), next_idx)`
/// when the attribute is `@if`, `@elif`, or `@else`, or `(None, next_idx)` for standard WGSL attributes.
pub(super) fn validate_attribute_at(
    unit: &str,
    events: &[StreamEvent<'_>],
    at_idx: usize,
    header: &Header,
) -> Result<(Option<CondAttrKind>, usize)> {
    let at_line = match events.get(at_idx) {
        Some(StreamEvent::Token(tok)) => tok.line,
        _ => 1,
    };
    let Some((name_idx, name_tok)) = next_token_index(events, at_idx.saturating_add(1)) else {
        return Ok((None, at_idx.saturating_add(1)));
    };
    let TokenKind::Ident(attr_name) = name_tok.kind else {
        return Ok((None, at_idx.saturating_add(1)));
    };

    match attr_name {
        ATTR_ELSE => {
            if let Some((_, after_else)) = next_token_index(events, name_idx.saturating_add(1))
                && after_else.kind == TokenKind::OpenParen
            {
                return Err(Error::new(
                    unit,
                    at_line,
                    ErrorKind::InvalidWeslCondAttr {
                        attr: "@else".to_owned(),
                        reason:
                            "`@else` takes no arguments; use `@elif(...)` for a conditional branch"
                                .to_owned(),
                    },
                ));
            }
            Ok((Some(CondAttrKind::Else), name_idx.saturating_add(1)))
        }
        ATTR_IF | ATTR_ELIF => {
            let cond_kind = if attr_name == ATTR_IF {
                CondAttrKind::If
            } else {
                CondAttrKind::Elif
            };
            validate_if_or_elif_attr(unit, events, name_idx, at_line, cond_kind, header)
        }
        _ => Ok((None, skip_standard_attr_args(events, name_idx))),
    }
}

fn validate_if_or_elif_attr(
    unit: &str,
    events: &[StreamEvent<'_>],
    name_idx: usize,
    at_line: usize,
    cond_kind: CondAttrKind,
    header: &Header,
) -> Result<(Option<CondAttrKind>, usize)> {
    let attr_label = cond_kind.attr_spelling();
    let Some((open_idx, open_tok)) = next_token_index(events, name_idx.saturating_add(1)) else {
        return Err(Error::new(
            unit,
            at_line,
            ErrorKind::InvalidWeslCondAttr {
                attr: attr_label.to_owned(),
                reason: "expected `(<feature-expr>)`".to_owned(),
            },
        ));
    };
    if open_tok.kind != TokenKind::OpenParen {
        return Err(Error::new(
            unit,
            at_line,
            ErrorKind::InvalidWeslCondAttr {
                attr: attr_label.to_owned(),
                reason: "expected `(<feature-expr>)` immediately after attribute name".to_owned(),
            },
        ));
    }

    let mut expr_tokens: Vec<Token<'_>> = Vec::new();
    let mut depth = 1_usize;
    let mut scan_idx = open_idx.saturating_add(1);
    let mut close_idx = None;

    while let Some((cur_idx, tok)) = next_token_index(events, scan_idx) {
        match tok.kind {
            TokenKind::OpenParen => {
                depth = depth.saturating_add(1);
                expr_tokens.push(tok.clone());
            }
            TokenKind::CloseParen => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    close_idx = Some(cur_idx);
                    break;
                }
                expr_tokens.push(tok.clone());
            }
            _ => expr_tokens.push(tok.clone()),
        }
        scan_idx = cur_idx.saturating_add(1);
    }

    let Some(end_paren_idx) = close_idx else {
        return Err(Error::new(
            unit,
            at_line,
            ErrorKind::InvalidWeslCondAttr {
                attr: attr_label.to_owned(),
                reason: "unterminated `(` in conditional attribute".to_owned(),
            },
        ));
    };

    if expr_tokens.last().map(|t| t.kind) == Some(TokenKind::Comma) && expr_tokens.len() > 1 {
        expr_tokens.pop();
    }

    validate_wesl_cond_expr(unit, at_line, attr_label, &expr_tokens, header)?;
    Ok((Some(cond_kind), end_paren_idx.saturating_add(1)))
}

fn skip_standard_attr_args(events: &[StreamEvent<'_>], name_idx: usize) -> usize {
    let Some((open_idx, open_tok)) = next_token_index(events, name_idx.saturating_add(1)) else {
        return name_idx.saturating_add(1);
    };
    if open_tok.kind != TokenKind::OpenParen {
        return name_idx.saturating_add(1);
    }
    let mut depth = 1_usize;
    let mut scan_idx = open_idx.saturating_add(1);
    while let Some((cur_idx, tok)) = next_token_index(events, scan_idx) {
        if tok.kind == TokenKind::OpenParen {
            depth = depth.saturating_add(1);
        } else if tok.kind == TokenKind::CloseParen {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return cur_idx.saturating_add(1);
            }
        }
        scan_idx = cur_idx.saturating_add(1);
    }
    scan_idx
}

/// Validates a WESL `@if(<expr>)` / `@elif(<expr>)` token slice against WESL's boolean
/// feature-flag grammar (enforcing W3C WGSL's prohibition on unparenthesized mixed `&&` and `||`)
/// and rejects any frontmatter declaration names.
fn validate_wesl_cond_expr(
    unit: &str,
    attr_line: usize,
    attr_label: &str,
    tokens: &[Token<'_>],
    header: &Header,
) -> Result<()> {
    if tokens.is_empty() {
        return Err(Error::new(
            unit,
            attr_line,
            ErrorKind::InvalidWeslCondAttr {
                attr: attr_label.to_owned(),
                reason: "empty feature expression inside `()`".to_owned(),
            },
        ));
    }
    let mut pos = 0_usize;
    parse_cond_binary(unit, attr_line, attr_label, tokens, &mut pos, 0, header)?;
    if let Some(extra) = tokens.get(pos) {
        let reason = if extra.kind == TokenKind::Comma {
            format!("`{attr_label}` expects a single boolean feature expression, found `,`")
        } else {
            format!(
                "unexpected `{}` in `{attr_label}`; WESL conditional attributes only allow `true`, `false`, feature-flag identifiers, `!`, `&&`, `||`, and parentheses (use `//!if` for numeric or parameter comparisons)",
                extra.kind.display_str()
            )
        };
        return Err(Error::new(
            unit,
            extra.line,
            ErrorKind::InvalidWeslCondAttr {
                attr: attr_label.to_owned(),
                reason,
            },
        ));
    }
    Ok(())
}

/// Parses unparenthesized `&&`-chains or `||`-chains while rejecting mixed `&&` and `||` at the
/// same parenthesis level (`wgsl-parse` `ParseError::MixedBinaryOperators`, W3C WGSL §8.16).
fn parse_cond_binary(
    unit: &str,
    attr_line: usize,
    attr_label: &str,
    tokens: &[Token<'_>],
    pos: &mut usize,
    depth: usize,
    header: &Header,
) -> Result<()> {
    parse_cond_unary(unit, attr_line, attr_label, tokens, pos, depth, header)?;
    let Some(first_op_tok) = tokens.get(*pos) else {
        return Ok(());
    };
    let chain_op = match first_op_tok.kind {
        TokenKind::AndAnd => TokenKind::AndAnd,
        TokenKind::OrOr => TokenKind::OrOr,
        _ => return Ok(()),
    };
    while let Some(op_tok) = tokens.get(*pos) {
        if op_tok.kind == chain_op {
            *pos = pos.saturating_add(1);
            parse_cond_unary(unit, attr_line, attr_label, tokens, pos, depth, header)?;
        } else if matches!(op_tok.kind, TokenKind::AndAnd | TokenKind::OrOr) {
            return Err(Error::new(
                unit,
                op_tok.line,
                ErrorKind::InvalidWeslCondAttr {
                    attr: attr_label.to_owned(),
                    reason: "cannot mix `&&` and `||` without explicit parentheses in WGSL/WESL"
                        .to_owned(),
                },
            ));
        } else {
            break;
        }
    }
    Ok(())
}

fn parse_cond_unary(
    unit: &str,
    attr_line: usize,
    attr_label: &str,
    tokens: &[Token<'_>],
    pos: &mut usize,
    depth: usize,
    header: &Header,
) -> Result<()> {
    if depth >= MAX_COND_EXPR_DEPTH {
        return Err(Error::new(
            unit,
            attr_line,
            ErrorKind::InvalidWeslCondAttr {
                attr: attr_label.to_owned(),
                reason: format!("expression nesting depth exceeds maximum ({MAX_COND_EXPR_DEPTH})"),
            },
        ));
    }
    if tokens.get(*pos).map(|t| t.kind) == Some(TokenKind::Bang) {
        *pos = pos.saturating_add(1);
        return parse_cond_unary(
            unit,
            attr_line,
            attr_label,
            tokens,
            pos,
            depth.saturating_add(1),
            header,
        );
    }
    parse_cond_primary(unit, attr_line, attr_label, tokens, pos, depth, header)
}

fn parse_cond_primary(
    unit: &str,
    attr_line: usize,
    attr_label: &str,
    tokens: &[Token<'_>],
    pos: &mut usize,
    depth: usize,
    header: &Header,
) -> Result<()> {
    let Some(tok) = tokens.get(*pos) else {
        let line = tokens.last().map_or(attr_line, |t| t.line);
        return Err(Error::new(
            unit,
            line,
            ErrorKind::InvalidWeslCondAttr {
                attr: attr_label.to_owned(),
                reason: "expected feature-flag identifier, `true`, `false`, `!`, or `(...)`"
                    .to_owned(),
            },
        ));
    };

    match tok.kind {
        TokenKind::OpenParen => {
            let open_line = tok.line;
            *pos = pos.saturating_add(1);
            if tokens.get(*pos).map(|t| t.kind) == Some(TokenKind::CloseParen) {
                return Err(Error::new(
                    unit,
                    open_line,
                    ErrorKind::InvalidWeslCondAttr {
                        attr: attr_label.to_owned(),
                        reason: "empty parenthesized `()` expression".to_owned(),
                    },
                ));
            }
            parse_cond_binary(
                unit,
                attr_line,
                attr_label,
                tokens,
                pos,
                depth.saturating_add(1),
                header,
            )?;
            if tokens.get(*pos).map(|t| t.kind) != Some(TokenKind::CloseParen) {
                return Err(Error::new(
                    unit,
                    open_line,
                    ErrorKind::InvalidWeslCondAttr {
                        attr: attr_label.to_owned(),
                        reason: "expected closing `)`".to_owned(),
                    },
                ));
            }
            *pos = pos.saturating_add(1);
            Ok(())
        }
        TokenKind::Ident(LIT_TRUE | LIT_FALSE) => {
            *pos = pos.saturating_add(1);
            Ok(())
        }
        TokenKind::Ident(ident) => {
            validate_cond_ident(unit, attr_label, tok.line, ident, tokens, pos, header)
        }
        other => Err(Error::new(
            unit,
            tok.line,
            ErrorKind::InvalidWeslCondAttr {
                attr: attr_label.to_owned(),
                reason: format!(
                    "unexpected `{}` in `{attr_label}`; WESL conditional attributes only allow `true`, `false`, feature-flag identifiers, `!`, `&&`, `||`, and parentheses (use `//!if` for numeric or parameter expressions)",
                    other.display_str()
                ),
            },
        )),
    }
}

fn validate_cond_ident(
    unit: &str,
    attr_label: &str,
    tok_line: usize,
    ident: &str,
    tokens: &[Token<'_>],
    pos: &mut usize,
    header: &Header,
) -> Result<()> {
    if ident == "_"
        || ident.starts_with("__")
        || FORBIDDEN_FEATURE_KEYWORDS.binary_search(&ident).is_ok()
        || WGSL_RESERVED_WORDS.binary_search(&ident).is_ok()
    {
        return Err(Error::new(
            unit,
            tok_line,
            ErrorKind::InvalidWeslCondAttr {
                attr: attr_label.to_owned(),
                reason: format!("`{ident}` is not a valid WESL feature-flag identifier"),
            },
        ));
    }
    if header.types.contains_key(ident)
        || header.enums.contains_key(ident)
        || header.consts.contains_key(ident)
        || header.params.contains_key(ident)
        || header.overrides.contains_key(ident)
        || header.is_generated_symbolic_const(ident)
    {
        return Err(Error::new(
            unit,
            tok_line,
            ErrorKind::DeclarationInWeslCondAttr {
                attr: attr_label.to_owned(),
                name: ident.to_owned(),
            },
        ));
    }
    *pos = pos.saturating_add(1);
    if let Some(after) = tokens.get(*pos)
        && matches!(after.kind, TokenKind::OpenParen | TokenKind::ColonColon)
    {
        return Err(Error::new(
            unit,
            after.line,
            ErrorKind::InvalidWeslCondAttr {
                attr: attr_label.to_owned(),
                reason: format!(
                    "feature flag `{ident}` must be a bare identifier without `{}`",
                    after.kind.display_str()
                ),
            },
        ));
    }
    Ok(())
}

/// Extracts every distinct WESL feature-flag identifier referenced inside `@if(...)` or
/// `@elif(...)` attributes across `source` (skipping comments and `true`/`false` literals),
/// preserving first-seen declaration order.
#[must_use]
pub(crate) fn parse_wesl_feature_flags(source: &str) -> Vec<String> {
    let events = super::lexer::lex_body_tokens(source, 0);
    let mut flags: Vec<String> = Vec::new();
    let mut idx = 0_usize;
    while let Some(ev) = events.get(idx) {
        let StreamEvent::Token(tok) = ev else {
            idx = idx.saturating_add(1);
            continue;
        };
        if tok.kind != TokenKind::At {
            idx = idx.saturating_add(1);
            continue;
        }
        let Some((name_idx, name_tok)) = next_token_index(&events, idx.saturating_add(1)) else {
            break;
        };
        if !matches!(name_tok.kind, TokenKind::Ident(ATTR_IF | ATTR_ELIF)) {
            idx = name_idx.saturating_add(1);
            continue;
        }
        let Some((open_idx, open_tok)) = next_token_index(&events, name_idx.saturating_add(1))
        else {
            break;
        };
        if open_tok.kind != TokenKind::OpenParen {
            idx = open_idx.saturating_add(1);
            continue;
        }
        let mut depth = 1_usize;
        let mut scan = open_idx.saturating_add(1);
        while let Some((cur, inner)) = next_token_index(&events, scan) {
            match inner.kind {
                TokenKind::OpenParen => depth = depth.saturating_add(1),
                TokenKind::CloseParen => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        scan = cur.saturating_add(1);
                        break;
                    }
                }
                TokenKind::Ident(id)
                    if id != LIT_TRUE
                        && id != LIT_FALSE
                        && id != "_"
                        && !id.starts_with("__")
                        && FORBIDDEN_FEATURE_KEYWORDS.binary_search(&id).is_err()
                        && WGSL_RESERVED_WORDS.binary_search(&id).is_err()
                        && !flags.iter().any(|existing| existing == id) =>
                {
                    flags.push(id.to_owned());
                }
                _ => {}
            }
            scan = cur.saturating_add(1);
        }
        idx = scan;
    }
    flags
}
