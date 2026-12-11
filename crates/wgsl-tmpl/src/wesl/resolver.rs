//! WESL `import` tree parser, path validator, and non-WGSL import rejection.

use std::collections::BTreeSet;

use super::{
    KW_IMPORT, KW_PRIVATE, KW_PUBLIC,
    keywords::FORBIDDEN_PATH_IDENTS,
    lexer::{
        StreamEvent, Token, TokenKind, lex_segment_tokens, next_token_index,
        strip_keyword_boundary, strip_leading_attrs_and_visibility,
    },
};
use crate::{
    error::{Error, ErrorKind, Result},
    names::{floor_char_boundary_188, is_identifier},
};

/// WESL `as` rename keyword inside `import` items.
const KW_AS: &str = "as";
/// WESL `package` root path origin keyword.
const KW_PACKAGE: &str = "package";
/// WESL `super` parent-module path origin keyword.
const KW_SUPER: &str = "super";
/// WESL `self` current-module path origin keyword.
const KW_SELF: &str = "self";
/// Maximum nested `{ ... }` depth inside a WESL `import` tree.
const MAX_IMPORT_COLLECTION_DEPTH: usize = 32;
/// Maximum preview length in characters when quoting an offending mid-block `import`.
const MAX_IMPORT_SNIPPET_CHARS: usize = 72;

/// Extracts canonical `::`-joined imported item paths from a module-scope WESL `import`
/// statement slice (comment-free, without trailing `;` or with `;`), returning an empty
/// `Vec` if `item` is not a WESL `import` statement.
#[must_use]
pub(crate) fn parse_wesl_import_paths(item: &str) -> Vec<String> {
    let body = strip_leading_attrs_and_visibility(item);
    let Some(after_import) = strip_keyword_boundary(body, KW_IMPORT) else {
        return Vec::new();
    };
    let mut raw_tokens = Vec::new();
    lex_segment_tokens(after_import.trim_end_matches(';'), 1, &mut raw_tokens);
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut pos = 0_usize;
    if collect_import_paths(&raw_tokens, &mut pos, &[], 0, &mut seen, &mut out).is_ok()
        && pos == raw_tokens.len()
    {
        out
    } else {
        Vec::new()
    }
}

/// Rejects module-scope WESL `import <path>;` statements inside `.tmpl.metal` or `.tmpl.glsl`
/// without falsely flagging valid C++14 MSL / GLSL field or variable identifiers named `import`
/// (such as `struct S { float import; };`, `x.import`, `ptr->import`, or `float import = 1.0;`).
pub(super) fn reject_imports_in_non_wgsl(unit: &str, events: &[StreamEvent<'_>]) -> Result<()> {
    let mut brace_depth = 0_usize;
    let mut paren_depth = 0_usize;
    let mut at_stmt_start = true;
    let mut preproc_line: Option<usize> = None;
    let mut idx = 0_usize;

    while let Some(ev) = events.get(idx) {
        if let StreamEvent::Token(tok) = ev {
            if let Some(pline) = preproc_line {
                if tok.line == pline {
                    idx = idx.saturating_add(1);
                    continue;
                }
                preproc_line = None;
                at_stmt_start = brace_depth == 0 && paren_depth == 0;
            }
            match tok.kind {
                TokenKind::Other("#") if brace_depth == 0 && paren_depth == 0 && at_stmt_start => {
                    preproc_line = Some(tok.line);
                }
                TokenKind::At if brace_depth == 0 && paren_depth == 0 && at_stmt_start => {
                    idx = skip_leading_attr_in_non_wgsl(events, idx);
                    continue;
                }
                TokenKind::OpenBrace => {
                    brace_depth = brace_depth.saturating_add(1);
                    at_stmt_start = false;
                }
                TokenKind::CloseBrace => {
                    brace_depth = brace_depth.saturating_sub(1);
                    at_stmt_start = brace_depth == 0 && paren_depth == 0;
                }
                TokenKind::OpenParen => {
                    paren_depth = paren_depth.saturating_add(1);
                    at_stmt_start = false;
                }
                TokenKind::CloseParen => {
                    paren_depth = paren_depth.saturating_sub(1);
                }
                TokenKind::Semi => {
                    at_stmt_start = brace_depth == 0 && paren_depth == 0;
                }
                TokenKind::Ident(KW_PUBLIC | KW_PRIVATE)
                    if brace_depth == 0 && paren_depth == 0 && at_stmt_start => {}
                TokenKind::Ident(KW_IMPORT)
                    if brace_depth == 0 && paren_depth == 0 && at_stmt_start =>
                {
                    let looks_like_wesl_import =
                        match next_token_index(events, idx.saturating_add(1)) {
                            Some((_, next)) => matches!(
                                next.kind,
                                TokenKind::OpenBrace
                                    | TokenKind::ColonColon
                                    | TokenKind::Semi
                                    | TokenKind::Ident(_)
                            ),
                            None => true,
                        };
                    if looks_like_wesl_import {
                        return Err(Error::new(
                            unit,
                            tok.line,
                            ErrorKind::InvalidWeslImport {
                                message: "WESL `import` statements are only valid in `.tmpl.wesl` and `.tmpl.wgsl` templates".to_owned(),
                            },
                        ));
                    }
                    at_stmt_start = false;
                }
                _ => {
                    at_stmt_start = false;
                }
            }
        }
        idx = idx.saturating_add(1);
    }
    Ok(())
}

fn skip_leading_attr_in_non_wgsl(events: &[StreamEvent<'_>], at_idx: usize) -> usize {
    let Some((name_idx, name_tok)) = next_token_index(events, at_idx.saturating_add(1)) else {
        return at_idx.saturating_add(1);
    };
    if !matches!(name_tok.kind, TokenKind::Ident(_)) {
        return at_idx.saturating_add(1);
    }
    let Some((open_idx, open_tok)) = next_token_index(events, name_idx.saturating_add(1)) else {
        return name_idx.saturating_add(1);
    };
    if open_tok.kind != TokenKind::OpenParen {
        return name_idx.saturating_add(1);
    }
    let mut depth = 1_usize;
    let mut scan = open_idx.saturating_add(1);
    while let Some((cur_idx, tok)) = next_token_index(events, scan) {
        if tok.kind == TokenKind::OpenParen {
            depth = depth.saturating_add(1);
        } else if tok.kind == TokenKind::CloseParen {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return cur_idx.saturating_add(1);
            }
        }
        scan = cur_idx.saturating_add(1);
    }
    scan
}

/// Formats a concise one-line snippet of an illegal mid-block `import` statement for diagnostics.
pub(super) fn format_import_snippet(events: &[StreamEvent<'_>], import_idx: usize) -> String {
    let mut out = String::from(KW_IMPORT);
    let mut scan = import_idx.saturating_add(1);
    let mut depth = 0_usize;
    while let Some((cur_idx, tok)) = next_token_index(events, scan) {
        match tok.kind {
            TokenKind::OpenBrace => {
                depth = depth.saturating_add(1);
                out.push_str(" {");
            }
            TokenKind::CloseBrace => {
                if depth == 0 {
                    break;
                }
                depth = depth.saturating_sub(1);
                out.push_str(" }");
            }
            TokenKind::Semi if depth == 0 => {
                out.push(';');
                break;
            }
            TokenKind::ColonColon | TokenKind::Comma => {
                out.push_str(tok.kind.display_str());
            }
            _ => {
                out.push(' ');
                out.push_str(tok.kind.display_str());
            }
        }
        if out.len() >= MAX_IMPORT_SNIPPET_CHARS {
            out.truncate(floor_char_boundary_188(&out, MAX_IMPORT_SNIPPET_CHARS));
            out.push_str("...");
            break;
        }
        scan = cur_idx.saturating_add(1);
    }
    out
}

/// Consumes a module-scope `import ...;` statement starting at `import_idx`, validates its
/// path/collection grammar, and returns the next event index after `;`.
pub(super) fn consume_and_validate_import(
    unit: &str,
    events: &[StreamEvent<'_>],
    import_idx: usize,
    import_line: usize,
) -> Result<usize> {
    let mut import_tokens: Vec<Token<'_>> = Vec::new();
    let mut collection_depth = 0_usize;
    let mut scan = import_idx.saturating_add(1);
    let mut semi_idx = None;

    while let Some((cur_idx, tok)) = next_token_index(events, scan) {
        match tok.kind {
            TokenKind::OpenBrace => {
                collection_depth = collection_depth.saturating_add(1);
                if collection_depth > MAX_IMPORT_COLLECTION_DEPTH {
                    return Err(Error::new(
                        unit,
                        tok.line,
                        ErrorKind::InvalidWeslImport {
                            message: format!(
                                "import collection nesting depth exceeds maximum ({MAX_IMPORT_COLLECTION_DEPTH})"
                            ),
                        },
                    ));
                }
                import_tokens.push(tok.clone());
            }
            TokenKind::CloseBrace => {
                if collection_depth == 0 {
                    return Err(Error::new(
                        unit,
                        tok.line,
                        ErrorKind::InvalidWeslImport {
                            message: "unmatched `}` in `import` statement".to_owned(),
                        },
                    ));
                }
                collection_depth = collection_depth.saturating_sub(1);
                import_tokens.push(tok.clone());
            }
            TokenKind::Semi if collection_depth == 0 => {
                semi_idx = Some(cur_idx);
                break;
            }
            _ => import_tokens.push(tok.clone()),
        }
        scan = cur_idx.saturating_add(1);
    }

    let Some(end_semi_idx) = semi_idx else {
        return Err(Error::new(
            unit,
            import_line,
            ErrorKind::InvalidWeslImport {
                message: "unterminated `import` statement (missing `;`)".to_owned(),
            },
        ));
    };

    if import_tokens.is_empty() {
        return Err(Error::new(
            unit,
            import_line,
            ErrorKind::InvalidWeslImport {
                message: "empty `import;` statement".to_owned(),
            },
        ));
    }

    let mut pos = 0_usize;
    let mut extracted = Vec::new();
    let mut seen = BTreeSet::new();
    if let Err((line, message)) =
        collect_import_paths(&import_tokens, &mut pos, &[], 0, &mut seen, &mut extracted)
    {
        return Err(Error::new(
            unit,
            line,
            ErrorKind::InvalidWeslImport { message },
        ));
    }
    if let Some(extra) = import_tokens.get(pos) {
        return Err(Error::new(
            unit,
            extra.line,
            ErrorKind::InvalidWeslImport {
                message: format!(
                    "unexpected token `{}` in `import` statement",
                    extra.kind.display_str()
                ),
            },
        ));
    }

    Ok(end_semi_idx.saturating_add(1))
}

/// Returns `true` when `ident` is a valid WESL `PathIdent` (`wgsl-parse` `grammar.lalrpop`).
fn is_valid_path_ident(ident: &str) -> bool {
    is_identifier(ident)
        && ident != "_"
        && !ident.starts_with("__")
        && FORBIDDEN_PATH_IDENTS.binary_search(&ident).is_err()
}

type ImportParseResult<T> = std::result::Result<T, (usize, String)>;

/// Recursive-descent parser matching `wgsl-parse` `ImportStatement` (`ModulePath? ImportContent`)
/// at `depth == 0` and `Import` (`(PathIdent "::")* ImportItem | (PathIdent "::")+ ImportCollection`)
/// inside `{ ... }` collections (`depth > 0`).
fn collect_import_paths<'a>(
    tokens: &[Token<'a>],
    pos: &mut usize,
    prefix: &[&'a str],
    depth: usize,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<String>,
) -> ImportParseResult<()> {
    if depth > MAX_IMPORT_COLLECTION_DEPTH {
        let line = tokens.get(*pos).map_or(1, |t| t.line);
        return Err((
            line,
            format!(
                "import collection nesting depth exceeds maximum ({MAX_IMPORT_COLLECTION_DEPTH})"
            ),
        ));
    }

    let mut path_segments: Vec<&'a str> = prefix.to_vec();
    let mut saw_origin_or_segment = false;

    if depth == 0 {
        saw_origin_or_segment |= consume_import_origin(tokens, pos, &mut path_segments)?;
    }

    while let Some(tok) = tokens.get(*pos) {
        if let TokenKind::Ident(seg) = tok.kind
            && tokens.get(pos.saturating_add(1)).map(|t| t.kind) == Some(TokenKind::ColonColon)
        {
            if !is_valid_path_ident(seg) {
                return Err((
                    tok.line,
                    format!("`{seg}` cannot be used as a module path segment in WESL `import`"),
                ));
            }
            path_segments.push(seg);
            *pos = pos.saturating_add(2);
            saw_origin_or_segment = true;
        } else {
            break;
        }
    }

    let Some(content_tok) = tokens.get(*pos) else {
        let line = tokens.last().map_or(1, |t| t.line);
        return Err((
            line,
            "trailing `::` in `import` path; expected an item identifier or `{ ... }` collection"
                .to_owned(),
        ));
    };

    match content_tok.kind {
        TokenKind::OpenBrace => {
            if depth > 0 && !saw_origin_or_segment {
                return Err((
                    content_tok.line,
                    "nested `{ ... }` collection inside an `import` list requires a `path::` prefix"
                        .to_owned(),
                ));
            }
            collect_import_collection(
                tokens,
                pos,
                content_tok.line,
                &path_segments,
                depth,
                seen,
                out,
            )
        }
        TokenKind::Ident(item_ident) => collect_import_item(
            tokens,
            pos,
            content_tok.line,
            item_ident,
            &path_segments,
            seen,
            out,
        ),
        other => Err((
            content_tok.line,
            format!(
                "expected identifier or `{{ ... }}` in `import` path, found `{}`",
                other.display_str()
            ),
        )),
    }
}

fn consume_import_origin<'a>(
    tokens: &[Token<'a>],
    pos: &mut usize,
    path_segments: &mut Vec<&'a str>,
) -> ImportParseResult<bool> {
    let Some(first) = tokens.get(*pos) else {
        return Ok(false);
    };
    if first.kind == TokenKind::ColonColon {
        return Err((
            first.line,
            "leading `::` is not valid in WESL `import`; use `package::`, `super::`, `self::`, or `<package>::`".to_owned(),
        ));
    }
    let TokenKind::Ident(word) = first.kind else {
        return Ok(false);
    };
    if tokens.get(pos.saturating_add(1)).map(|t| t.kind) != Some(TokenKind::ColonColon) {
        return Ok(false);
    }
    match word {
        KW_PACKAGE | KW_SELF => {
            path_segments.push(word);
            *pos = pos.saturating_add(2);
            Ok(true)
        }
        KW_SUPER => {
            path_segments.push(KW_SUPER);
            *pos = pos.saturating_add(2);
            while tokens.get(*pos).map(|t| t.kind) == Some(TokenKind::Ident(KW_SUPER))
                && tokens.get(pos.saturating_add(1)).map(|t| t.kind) == Some(TokenKind::ColonColon)
            {
                path_segments.push(KW_SUPER);
                *pos = pos.saturating_add(2);
            }
            Ok(true)
        }
        other if is_valid_path_ident(other) => {
            path_segments.push(other);
            *pos = pos.saturating_add(2);
            Ok(true)
        }
        other => Err((
            first.line,
            format!("invalid module origin `{other}` in `import` path"),
        )),
    }
}

fn collect_import_collection<'a>(
    tokens: &[Token<'a>],
    pos: &mut usize,
    open_line: usize,
    path_segments: &[&'a str],
    depth: usize,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<String>,
) -> ImportParseResult<()> {
    *pos = pos.saturating_add(1);
    if tokens.get(*pos).map(|t| t.kind) == Some(TokenKind::CloseBrace) {
        return Err((
            open_line,
            "empty `{}` collection in `import` statement".to_owned(),
        ));
    }
    let mut count = 0_usize;
    loop {
        if tokens.get(*pos).map(|t| t.kind) == Some(TokenKind::CloseBrace) {
            break;
        }
        collect_import_paths(
            tokens,
            pos,
            path_segments,
            depth.saturating_add(1),
            seen,
            out,
        )?;
        count = count.saturating_add(1);
        match tokens.get(*pos).map(|t| (t.kind, t.line)) {
            Some((TokenKind::Comma, _)) => {
                *pos = pos.saturating_add(1);
            }
            Some((TokenKind::CloseBrace, _)) => break,
            Some((other, line)) => {
                return Err((
                    line,
                    format!(
                        "expected `,` or `}}` in `import` collection, found `{}`",
                        other.display_str()
                    ),
                ));
            }
            None => {
                return Err((open_line, "unclosed `{` in `import` collection".to_owned()));
            }
        }
    }
    if count == 0 {
        return Err((
            open_line,
            "empty `{}` collection in `import` statement".to_owned(),
        ));
    }
    *pos = pos.saturating_add(1);
    Ok(())
}

fn collect_import_item(
    tokens: &[Token<'_>],
    pos: &mut usize,
    item_line: usize,
    item_ident: &str,
    path_segments: &[&str],
    seen: &mut BTreeSet<String>,
    out: &mut Vec<String>,
) -> ImportParseResult<()> {
    if !is_valid_path_ident(item_ident) {
        return Err((
            item_line,
            format!("`{item_ident}` is not a valid imported item name in WESL `import`"),
        ));
    }
    *pos = pos.saturating_add(1);
    if tokens.get(*pos).map(|t| t.kind) == Some(TokenKind::Ident(KW_AS)) {
        let as_line = tokens.get(*pos).map_or(item_line, |t| t.line);
        *pos = pos.saturating_add(1);
        let Some(alias_tok) = tokens.get(*pos) else {
            return Err((
                as_line,
                "expected alias identifier after `as` in `import`".to_owned(),
            ));
        };
        let TokenKind::Ident(alias_ident) = alias_tok.kind else {
            return Err((
                alias_tok.line,
                format!(
                    "expected alias identifier after `as`, found `{}`",
                    alias_tok.kind.display_str()
                ),
            ));
        };
        if !is_valid_path_ident(alias_ident) {
            return Err((
                alias_tok.line,
                format!("`{alias_ident}` is not a valid import alias identifier"),
            ));
        }
        *pos = pos.saturating_add(1);
    }

    let mut full_path = String::new();
    for seg in path_segments {
        full_path.push_str(seg);
        full_path.push_str("::");
    }
    full_path.push_str(item_ident);
    if seen.insert(full_path.clone()) {
        out.push(full_path);
    }
    Ok(())
}
