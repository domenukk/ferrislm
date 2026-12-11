//! Canonical WESL `TranslationUnit` prologue hoister (`ImportStatement* GlobalDirective* GlobalDeclaration*`).

use std::collections::BTreeSet;

use super::{
    KW_DIAGNOSTIC, KW_ENABLE, KW_IMPORT, KW_PRIVATE, KW_PUBLIC, KW_REQUIRES, Token, TokenKind,
    TopLevelSection, find_balanced_paren_end, lex_segment_tokens, strip_keyword_boundary,
    strip_leading_attrs_and_visibility,
};
use crate::{comment::CommentState, names::is_identifier_char};

/// One top-level module item sliced from an expanded WGSL/WESL module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WeslModuleItem<'a> {
    /// Raw slice from the input (preserving comments and formatting attached to this item).
    pub(crate) raw: &'a str,
    /// Comment-stripped content of the item.
    pub(crate) clean: String,
    /// `TranslationUnit` section classification (`Import`, `Directive`, or `Declaration`).
    pub(crate) section: TopLevelSection,
    /// `true` if the item carries any leading `@...` attribute (such as `@if`, `@elif`, `@else`).
    pub(crate) has_attributes: bool,
    /// `true` if the item starts with `@elif` or `@else` (continuing a sibling conditional chain).
    pub(crate) continues_cond_chain: bool,
}

/// Reorders an expanded WESL module into strict `wgsl-parse` / W3C WESL `TranslationUnit` order:
///
/// 1. Leading file comments (before the first module-scope token),
/// 2. All module-scope `ImportStatement`s (`[ @attr ]* [ public | private ]? import ...;`),
///    hoisted from the root template and any spliced `//!include` fragments, deduplicating
///    identical unattributed imports in first-seen order while keeping `@if`/`@elif`/`@else`
///    chains intact,
/// 3. All module-scope `GlobalDirective`s (`enable`, `requires`, `diagnostic`), deduplicating
///    identical unattributed directives,
/// 4. All remaining `GlobalDeclaration`s (`alias`, `override`, `const`, `struct`, `var`, `fn`,
///    `const_assert`, `@if(...) { ... }`), followed by any trailing file comments.
#[must_use]
pub(crate) fn canonicalize_wesl_module(source: &str) -> String {
    canonicalize_wesl_impl(source).unwrap_or_else(|| source.to_owned())
}

/// Owned fast path for [`canonicalize_wesl_module`]: returns `source` without allocating or
/// copying whenever module-scope items are already in canonical `(Import* Directive* Declaration*)`
/// order with zero duplicate unattributed imports or directives.
#[must_use]
pub(crate) fn canonicalize_wesl_module_owned(source: String) -> String {
    match canonicalize_wesl_impl(&source) {
        Some(rewritten) => rewritten,
        None => source,
    }
}

/// Returns `true` when a standalone module preamble slice (`source[..preamble_end]`) consists
/// solely of ordered, duplicate-free `Import* Directive*` items with no trailing duplicate state
/// requiring whole-module rewriting when followed purely by declarations.
#[must_use]
pub(crate) fn is_canonical_wesl_preamble(preamble: &str) -> bool {
    if preamble.is_empty() {
        return true;
    }
    let split = split_source_preserving_slices(preamble);
    split
        .items
        .iter()
        .all(|it| it.section != TopLevelSection::Declaration)
        && is_already_ordered_and_unique(&split.items)
}

/// Returns `true` when `items` is monotonically ordered (`Import <= Directive <= Declaration`)
/// and every unattributed `Import` and `Directive` is strictly unique.
fn is_already_ordered_and_unique(items: &[WeslModuleItem<'_>]) -> bool {
    let already_ordered = items
        .iter()
        .zip(items.iter().skip(1))
        .all(|(left, right)| section_rank(left.section) <= section_rank(right.section));
    if !already_ordered {
        return false;
    }
    let mut import_count = 0_usize;
    let mut directive_count = 0_usize;
    for item in items {
        match item.section {
            TopLevelSection::Import => import_count = import_count.saturating_add(1),
            TopLevelSection::Directive => directive_count = directive_count.saturating_add(1),
            TopLevelSection::Declaration => break,
        }
    }
    if import_count <= 1 && directive_count <= 1 {
        return true;
    }
    let mut seen_imports: BTreeSet<String> = BTreeSet::new();
    let mut seen_directives: BTreeSet<String> = BTreeSet::new();
    let mut seen_enables: BTreeSet<String> = BTreeSet::new();
    let mut seen_requires: BTreeSet<String> = BTreeSet::new();
    for (idx, item) in items.iter().enumerate() {
        if item.section == TopLevelSection::Declaration {
            break;
        }
        let next_continues = items
            .get(idx.saturating_add(1))
            .is_some_and(|next| next.section == item.section && next.continues_cond_chain);
        if item.has_attributes || next_continues {
            continue;
        }
        match item.section {
            TopLevelSection::Import => {
                if item.raw.trim().contains('\n')
                    && split_leading_comment_blank_lines(item.raw.trim()) != item.raw.trim()
                {
                    return false;
                }
                if !seen_imports.insert(normalize_token_key(&item.clean)) {
                    return false;
                }
            }
            TopLevelSection::Directive => {
                if let Some(deduped) = dedup_enable_or_requires_directive(
                    item.raw,
                    &item.clean,
                    &mut seen_enables,
                    &mut seen_requires,
                ) {
                    if deduped != item.raw.trim() {
                        return false;
                    }
                } else if !seen_directives.insert(normalize_token_key(&item.clean)) {
                    return false;
                }
            }
            TopLevelSection::Declaration => break,
        }
    }
    true
}

/// Returns `Some(rewritten)` when `source` requires hoisting or deduplication, or `None` when
/// `source` is already in canonical order.
fn canonicalize_wesl_impl(source: &str) -> Option<String> {
    let split = split_source_preserving_slices(source);
    if split.items.is_empty() || is_already_ordered_and_unique(&split.items) {
        return None;
    }

    let mut imports_bucket: Vec<&str> = Vec::new();
    let mut directives_bucket: Vec<String> = Vec::new();
    let mut decls_bucket: Vec<&str> = Vec::new();

    let mut seen_unattributed_imports: BTreeSet<String> = BTreeSet::new();
    let mut seen_unattributed_directives: BTreeSet<String> = BTreeSet::new();
    let mut seen_enabled_exts: BTreeSet<String> = BTreeSet::new();
    let mut seen_required_feats: BTreeSet<String> = BTreeSet::new();

    for (idx, item) in split.items.iter().enumerate() {
        let next_continues_chain = split
            .items
            .get(idx.saturating_add(1))
            .is_some_and(|next| next.section == item.section && next.continues_cond_chain);
        let can_dedup = !item.has_attributes && !next_continues_chain;

        match item.section {
            TopLevelSection::Import => {
                if can_dedup {
                    let key = normalize_token_key(&item.clean);
                    if !seen_unattributed_imports.insert(key) {
                        continue;
                    }
                }
                imports_bucket.push(item.raw.trim());
            }
            TopLevelSection::Directive => {
                if can_dedup {
                    if let Some(deduped) = dedup_enable_or_requires_directive(
                        item.raw,
                        &item.clean,
                        &mut seen_enabled_exts,
                        &mut seen_required_feats,
                    ) {
                        if !deduped.is_empty() {
                            directives_bucket.push(deduped);
                        }
                        continue;
                    }
                    let key = normalize_token_key(&item.clean);
                    if !seen_unattributed_directives.insert(key) {
                        continue;
                    }
                }
                directives_bucket.push(item.raw.trim().to_owned());
            }
            TopLevelSection::Declaration => {
                decls_bucket.push(item.raw.trim_matches('\n'));
            }
        }
    }

    let mut out = String::with_capacity(source.len().saturating_add(8));
    if !split.leading_comments.trim().is_empty() {
        out.push_str(split.leading_comments.trim_matches('\n'));
        out.push('\n');
    }

    for imp in &imports_bucket {
        out.push_str(split_leading_comment_blank_lines(imp).as_str());
        out.push('\n');
    }
    for dir in &directives_bucket {
        out.push_str(dir.as_str());
        out.push('\n');
    }
    for decl in &decls_bucket {
        if !decl.trim().is_empty() {
            out.push_str(decl);
            out.push('\n');
        }
    }
    if !split.trailing_comments.trim().is_empty() {
        out.push_str(split.trailing_comments.trim_matches('\n'));
        out.push('\n');
    }
    if source.is_empty() {
        out.clear();
    }
    Some(out)
}

const fn section_rank(section: TopLevelSection) -> u8 {
    match section {
        TopLevelSection::Import => 0,
        TopLevelSection::Directive => 1,
        TopLevelSection::Declaration => 2,
    }
}

/// Returns the 1-based line number of the first module-scope WESL `import` statement in `source`,
/// if any exists.
#[must_use]
pub(crate) fn find_wesl_import_line(source: &str) -> Option<usize> {
    let split = split_source_preserving_slices(source);
    let mut byte_cursor = split.leading_comments.len();
    for item in &split.items {
        if item.section == TopLevelSection::Import {
            let prefix_newlines = source
                .get(..byte_cursor)
                .map_or(0, |s| s.bytes().filter(|&b| b == b'\n').count());
            let item_lead_newlines = item
                .raw
                .bytes()
                .take_while(u8::is_ascii_whitespace)
                .filter(|&b| b == b'\n')
                .count();
            return Some(
                1_usize
                    .saturating_add(prefix_newlines)
                    .saturating_add(item_lead_newlines),
            );
        }
        byte_cursor = byte_cursor.saturating_add(item.raw.len());
    }
    None
}

/// Hoists module-scope `enable` / `requires` / `diagnostic` directives above declarations when an
/// `//!include` fragment spliced a directive mid-module, leaving already-ordered WGSL untouched.
#[must_use]
pub(crate) fn hoist_wgsl_directives_if_needed(source: String) -> String {
    let split = split_source_preserving_slices(&source);
    let already_ordered = split
        .items
        .iter()
        .zip(split.items.iter().skip(1))
        .all(|(left, right)| section_rank(left.section) <= section_rank(right.section));
    if already_ordered {
        source
    } else {
        canonicalize_wesl_module(&source)
    }
}

/// Collapses blank lines between leading item comments and a hoisted `import` statement so
/// hoisting a commented import to the top of a module is strictly idempotent (`f(f(x)) == f(x)`).
fn split_leading_comment_blank_lines(raw_trimmed: &str) -> String {
    let mut lines_out = Vec::new();
    let mut comments = CommentState::new();
    let mut reached_code = false;
    for line in raw_trimmed.lines() {
        if reached_code {
            lines_out.push(line);
        } else {
            let mut has_code = false;
            comments.for_each_code_segment(line, |seg| {
                if !seg.trim().is_empty() {
                    has_code = true;
                }
            });
            if has_code {
                reached_code = true;
                lines_out.push(line);
            } else if comments.in_block_comment() || !line.trim().is_empty() {
                lines_out.push(line);
            }
        }
    }
    lines_out.join("\n")
}

/// Deduplicates individual extension/feature names inside unattributed `enable ...;` and
/// `requires ...;` directives so `enable f16;` + `enable f16, subgroups;` never emits duplicate `f16`,
/// while preserving `raw` verbatim (including attached comments) when every item in the directive is novel.
fn dedup_enable_or_requires_directive(
    raw: &str,
    clean: &str,
    seen_enabled: &mut BTreeSet<String>,
    seen_required: &mut BTreeSet<String>,
) -> Option<String> {
    let body = clean.trim().trim_end_matches(';').trim();
    if let Some(rest) = strip_keyword_boundary(body, KW_ENABLE) {
        let all: Vec<&str> = rest
            .split(',')
            .map(str::trim)
            .filter(|e| !e.is_empty())
            .collect();
        let novel: Vec<&str> = all
            .iter()
            .copied()
            .filter(|e| seen_enabled.insert((*e).to_owned()))
            .collect();
        return Some(if novel.is_empty() {
            String::new()
        } else if novel.len() == all.len() {
            split_leading_comment_blank_lines(raw.trim())
        } else {
            format!("enable {};", novel.join(", "))
        });
    }
    if let Some(rest) = strip_keyword_boundary(body, KW_REQUIRES) {
        let all: Vec<&str> = rest
            .split(',')
            .map(str::trim)
            .filter(|f| !f.is_empty())
            .collect();
        let novel: Vec<&str> = all
            .iter()
            .copied()
            .filter(|f| seen_required.insert((*f).to_owned()))
            .collect();
        return Some(if novel.is_empty() {
            String::new()
        } else if novel.len() == all.len() {
            split_leading_comment_blank_lines(raw.trim())
        } else {
            format!("requires {};", novel.join(", "))
        });
    }
    None
}

/// Normalizes a comment-free statement into a canonical whitespace-insensitive token string
/// for exact unattributed import/directive deduplication.
fn normalize_token_key(clean: &str) -> String {
    let mut tokens: Vec<Token<'_>> = Vec::new();
    lex_segment_tokens(clean, 1, &mut tokens);
    let mut key = String::with_capacity(clean.len());
    for tok in tokens {
        key.push_str(tok.kind.display_str());
        key.push(' ');
    }
    key
}

/// Splits a comment-free WGSL/WESL source string into module-scope item slices, accurately
/// keeping `{ ... }` collection braces inside `import pkg::{a, b};` attached through `;`.
#[must_use]
pub(crate) fn split_wesl_module_items(clean: &str) -> Vec<&str> {
    let mut items = Vec::new();
    let mut depth = 0_usize;
    let mut paren_depth = 0_usize;
    let mut start = 0_usize;
    let mut current_is_import: Option<bool> = None;

    for (idx, ch) in clean.char_indices() {
        if depth == 0
            && paren_depth == 0
            && current_is_import.is_none()
            && !ch.is_whitespace()
            && let Some(rest) = clean.get(idx..)
        {
            let stripped = strip_leading_attrs_and_visibility(rest);
            if !stripped.is_empty() {
                current_is_import = Some(strip_keyword_boundary(stripped, KW_IMPORT).is_some());
            }
        }
        match ch {
            '(' => paren_depth = paren_depth.saturating_add(1),
            ')' => paren_depth = paren_depth.saturating_sub(1),
            '{' if paren_depth == 0 => depth = depth.saturating_add(1),
            '}' if paren_depth == 0 => {
                depth = depth.saturating_sub(1);
                if depth == 0 && current_is_import != Some(true) {
                    let end = idx.saturating_add(1);
                    if let Some(slice) = clean.get(start..end) {
                        items.push(slice);
                    }
                    start = end;
                    current_is_import = None;
                }
            }
            ';' if depth == 0 && paren_depth == 0 => {
                let end = idx.saturating_add(1);
                if let Some(slice) = clean.get(start..end) {
                    items.push(slice);
                }
                start = end;
                current_is_import = None;
            }
            _ => {}
        }
    }
    if let Some(tail) = clean.get(start..)
        && !tail.trim().is_empty()
    {
        items.push(tail);
    }
    items
}

struct SplitModule<'a> {
    leading_comments: &'a str,
    items: Vec<WeslModuleItem<'a>>,
    trailing_comments: &'a str,
}

/// Splits raw `source` (with comments intact) into leading comments, classified module-scope
/// items, and trailing comments.
fn split_source_preserving_slices(source: &str) -> SplitModule<'_> {
    let Some(first_code_byte) = find_first_code_byte(source) else {
        return SplitModule {
            leading_comments: source,
            items: Vec::new(),
            trailing_comments: "",
        };
    };

    // Preserve standalone file-banner comments at the top of `source`, advancing ONLY at the
    // end of pure-comment/whitespace lines where no `/* ... */` block comment remains open
    // (never slicing inside a multi-line `/* ... */` block that closes on the first item's line!).
    let mut header_comments = CommentState::new();
    let mut safe_leading_end = 0_usize;
    let mut scan_offset = 0_usize;
    for raw_line in source.split_inclusive('\n') {
        let line_end = scan_offset.saturating_add(raw_line.len());
        if line_end > first_code_byte {
            break;
        }
        let mut saw_code_on_line = false;
        header_comments.for_each_code_segment(raw_line, |seg| {
            if !seg.trim().is_empty() {
                saw_code_on_line = true;
            }
        });
        if saw_code_on_line {
            break;
        }
        if !header_comments.in_block_comment() {
            safe_leading_end = line_end;
        }
        scan_offset = line_end;
    }
    let leading_comments = source.get(..safe_leading_end).unwrap_or("");

    let mut items: Vec<WeslModuleItem<'_>> = Vec::new();
    let mut item_raw_start = safe_leading_end;
    let mut clean_buf = String::new();
    let mut brace_depth = 0_usize;
    let mut paren_depth = 0_usize;
    let mut decided_section: Option<TopLevelSection> = None;
    let mut has_unclosed_item = false;

    let mut comments = CommentState::new();
    let mut line_offset = 0_usize;
    for line in source.split_inclusive('\n') {
        comments.for_each_code_span(line, |span| {
            let span_start = line_offset.saturating_add(span.start);
            let span_end = line_offset.saturating_add(span.end);
            let Some(seg) = source.get(span_start..span_end) else {
                return;
            };
            if seg.is_empty() {
                return;
            }
            let mut byte_idx = 0_usize;
            let bytes = seg.as_bytes();
            while let Some(&b) = bytes.get(byte_idx) {
                let abs_idx = span_start.saturating_add(byte_idx);
                // Fast path: once a declaration head is classified, skip copying its body into
                // `clean_buf` and scan only ASCII structural delimiters `( ) { } ;`.
                if decided_section == Some(TopLevelSection::Declaration) {
                    byte_idx = byte_idx.saturating_add(1);
                    match b {
                        b'(' => paren_depth = paren_depth.saturating_add(1),
                        b')' => paren_depth = paren_depth.saturating_sub(1),
                        b'{' if paren_depth == 0 => brace_depth = brace_depth.saturating_add(1),
                        b'}' if paren_depth == 0 => {
                            brace_depth = brace_depth.saturating_sub(1);
                            if brace_depth == 0 {
                                let raw_end = consume_same_line_trailing_comment(
                                    source,
                                    abs_idx.saturating_add(1),
                                );
                                push_declaration_item(
                                    source,
                                    item_raw_start,
                                    raw_end,
                                    &clean_buf,
                                    &mut items,
                                );
                                item_raw_start = skip_single_newline(source, raw_end);
                                clean_buf.clear();
                                decided_section = None;
                                has_unclosed_item = false;
                            }
                        }
                        b';' if brace_depth == 0 && paren_depth == 0 => {
                            let raw_end = consume_same_line_trailing_comment(
                                source,
                                abs_idx.saturating_add(1),
                            );
                            push_declaration_item(
                                source,
                                item_raw_start,
                                raw_end,
                                &clean_buf,
                                &mut items,
                            );
                            item_raw_start = skip_single_newline(source, raw_end);
                            clean_buf.clear();
                            decided_section = None;
                            has_unclosed_item = false;
                        }
                        _ => {}
                    }
                    continue;
                }

                let ch = seg
                    .get(byte_idx..)
                    .and_then(|tail| tail.chars().next())
                    .unwrap_or('\0');
                byte_idx = byte_idx.saturating_add(ch.len_utf8().max(1));
                clean_buf.push(ch);
                if !ch.is_whitespace() {
                    has_unclosed_item = true;
                }

                if decided_section.is_none()
                    && brace_depth == 0
                    && paren_depth == 0
                    && let Some(classified) = try_classify_partial_head(&clean_buf)
                {
                    decided_section = Some(classified);
                }

                let is_import_stmt = decided_section == Some(TopLevelSection::Import);
                match ch {
                    '(' => paren_depth = paren_depth.saturating_add(1),
                    ')' => paren_depth = paren_depth.saturating_sub(1),
                    '{' if paren_depth == 0 => brace_depth = brace_depth.saturating_add(1),
                    '}' if paren_depth == 0 => {
                        brace_depth = brace_depth.saturating_sub(1);
                        if brace_depth == 0 && !is_import_stmt {
                            let raw_end = consume_same_line_trailing_comment(
                                source,
                                abs_idx.saturating_add(1),
                            );
                            push_classified_item(
                                source,
                                item_raw_start,
                                raw_end,
                                &clean_buf,
                                &mut items,
                            );
                            item_raw_start = skip_single_newline(source, raw_end);
                            clean_buf.clear();
                            decided_section = None;
                            has_unclosed_item = false;
                        }
                    }
                    ';' if brace_depth == 0 && paren_depth == 0 => {
                        let raw_end =
                            consume_same_line_trailing_comment(source, abs_idx.saturating_add(1));
                        push_classified_item(
                            source,
                            item_raw_start,
                            raw_end,
                            &clean_buf,
                            &mut items,
                        );
                        item_raw_start = skip_single_newline(source, raw_end);
                        clean_buf.clear();
                        decided_section = None;
                        has_unclosed_item = false;
                    }
                    _ => {}
                }
            }
            if decided_section != Some(TopLevelSection::Declaration) && !clean_buf.is_empty() {
                clean_buf.push(' ');
            }
        });
        line_offset = line_offset.saturating_add(line.len());
    }

    let trailing_comments = if !has_unclosed_item || clean_buf.trim().is_empty() {
        source.get(item_raw_start..).unwrap_or("")
    } else if decided_section == Some(TopLevelSection::Declaration) {
        push_declaration_item(source, item_raw_start, source.len(), &clean_buf, &mut items);
        ""
    } else {
        push_classified_item(source, item_raw_start, source.len(), &clean_buf, &mut items);
        ""
    };

    SplitModule {
        leading_comments,
        items,
        trailing_comments,
    }
}

/// Returns the byte offset of the first non-comment character in `source`, if any.
fn find_first_code_byte(source: &str) -> Option<usize> {
    let mut comments = CommentState::new();
    let mut line_offset = 0_usize;
    let mut found: Option<usize> = None;
    for line in source.split_inclusive('\n') {
        comments.for_each_code_span(line, |span| {
            if found.is_none() && span.start < span.end {
                let start = line_offset.saturating_add(span.start);
                let end = line_offset.saturating_add(span.end);
                if let Some(seg) = source.get(start..end)
                    && let Some(non_ws) = seg.find(|c: char| !c.is_whitespace())
                {
                    found = Some(start.saturating_add(non_ws));
                }
            }
        });
        if found.is_some() {
            return found;
        }
        line_offset = line_offset.saturating_add(line.len());
    }
    None
}

/// Pushes a classified `TopLevelSection::Declaration` item without cloning its body into `clean`.
fn push_declaration_item<'a>(
    source: &'a str,
    raw_start: usize,
    raw_end: usize,
    clean_head: &str,
    out: &mut Vec<WeslModuleItem<'a>>,
) {
    let Some(raw) = source.get(raw_start..raw_end) else {
        return;
    };
    let trimmed_head = clean_head.trim_start();
    let has_attributes = trimmed_head.starts_with('@');
    let continues_cond_chain = has_attributes && starts_with_elif_or_else_attr(trimmed_head);
    out.push(WeslModuleItem {
        raw,
        clean: String::new(),
        section: TopLevelSection::Declaration,
        has_attributes,
        continues_cond_chain,
    });
}

/// Extends `pos` through any trailing whitespace, `// ...` line comment, or closed `/* ... */`
/// comment on the same line (when no further code token appears on that line).
fn consume_same_line_trailing_comment(source: &str, pos: usize) -> usize {
    let Some(tail) = source.get(pos..) else {
        return pos;
    };
    let line_len = tail.find('\n').unwrap_or(tail.len());
    let same_line = tail.get(..line_len).unwrap_or("");
    let mut local_comments = CommentState::new();
    let mut has_more_code = false;
    local_comments.for_each_code_segment(same_line, |seg| {
        if !seg.trim().is_empty() {
            has_more_code = true;
        }
    });
    if !has_more_code && !local_comments.in_block_comment() {
        pos.saturating_add(line_len)
    } else {
        pos
    }
}

/// Advances past one `\r\n` or `\n` at `pos` if present.
fn skip_single_newline(source: &str, pos: usize) -> usize {
    let Some(tail) = source.get(pos..) else {
        return pos;
    };
    if tail.starts_with("\r\n") {
        pos.saturating_add(2)
    } else if tail.starts_with('\n') {
        pos.saturating_add(1)
    } else {
        pos
    }
}

/// Attempts to classify `clean_head` once a complete keyword or `{` after leading attributes
/// and visibility has arrived in `clean_head`.
fn try_classify_partial_head(clean_head: &str) -> Option<TopLevelSection> {
    let mut s = clean_head.trim_start();
    while let Some(after_at) = s.strip_prefix('@') {
        let after_at = after_at.trim_start();
        let ident_len = after_at
            .find(|c: char| !is_identifier_char(c))
            .unwrap_or(after_at.len());
        if ident_len == 0 || ident_len == after_at.len() {
            return None;
        }
        let after_name = after_at.get(ident_len..)?.trim_start();
        if after_name.is_empty() {
            return None;
        }
        if after_name.starts_with('(') {
            let close_idx = find_balanced_paren_end(after_name)?;
            s = after_name.get(close_idx..)?.trim_start();
        } else {
            s = after_name;
        }
    }
    if s.is_empty() {
        return None;
    }
    if s.starts_with('{') {
        return Some(TopLevelSection::Declaration);
    }
    if let Some(after_vis) =
        strip_keyword_boundary(s, KW_PUBLIC).or_else(|| strip_keyword_boundary(s, KW_PRIVATE))
    {
        if after_vis.is_empty() {
            return None;
        }
        s = after_vis;
    }
    let kw_len = s.find(|c: char| !is_identifier_char(c)).unwrap_or(s.len());
    if kw_len == s.len() {
        // Still accumulating the leading keyword characters; wait for a boundary char.
        return None;
    }
    let kw = s.get(..kw_len)?;
    match kw {
        KW_IMPORT => Some(TopLevelSection::Import),
        KW_ENABLE | KW_REQUIRES | KW_DIAGNOSTIC => Some(TopLevelSection::Directive),
        _ => Some(TopLevelSection::Declaration),
    }
}

fn push_classified_item<'a>(
    source: &'a str,
    raw_start: usize,
    raw_end: usize,
    clean_buf: &str,
    out: &mut Vec<WeslModuleItem<'a>>,
) {
    let trimmed_clean = clean_buf.trim();
    if trimmed_clean.is_empty() || trimmed_clean == ";" {
        return;
    }
    let Some(raw) = source.get(raw_start..raw_end) else {
        return;
    };
    let has_attributes = trimmed_clean.starts_with('@');
    let continues_cond_chain = starts_with_elif_or_else_attr(trimmed_clean);
    let stripped = strip_leading_attrs_and_visibility(trimmed_clean);
    let section = if strip_keyword_boundary(stripped, KW_IMPORT).is_some() {
        TopLevelSection::Import
    } else if strip_keyword_boundary(stripped, KW_ENABLE).is_some()
        || strip_keyword_boundary(stripped, KW_REQUIRES).is_some()
        || strip_keyword_boundary(stripped, KW_DIAGNOSTIC).is_some()
    {
        TopLevelSection::Directive
    } else {
        TopLevelSection::Declaration
    };
    out.push(WeslModuleItem {
        raw,
        clean: trimmed_clean.to_owned(),
        section,
        has_attributes,
        continues_cond_chain,
    });
}

fn starts_with_elif_or_else_attr(trimmed_clean: &str) -> bool {
    let mut tokens: Vec<Token<'_>> = Vec::new();
    lex_segment_tokens(trimmed_clean, 1, &mut tokens);
    let mut idx = 0_usize;
    while let Some(tok) = tokens.get(idx) {
        if tok.kind != TokenKind::At {
            break;
        }
        let Some(name_tok) = tokens.get(idx.saturating_add(1)) else {
            break;
        };
        if matches!(name_tok.kind, TokenKind::Ident("elif" | "else")) {
            return true;
        }
        idx = idx.saturating_add(2);
        if tokens.get(idx).map(|t| t.kind) == Some(TokenKind::OpenParen) {
            let mut depth = 1_usize;
            idx = idx.saturating_add(1);
            while let Some(inner) = tokens.get(idx) {
                if inner.kind == TokenKind::OpenParen {
                    depth = depth.saturating_add(1);
                } else if inner.kind == TokenKind::CloseParen {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        idx = idx.saturating_add(1);
                        break;
                    }
                }
                idx = idx.saturating_add(1);
            }
        }
    }
    false
}
