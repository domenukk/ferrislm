//! Reader-mode HTML-to-Markdown extraction and filename-aware syntax highlighting.
//!
//! Shared across CLI, TUI, Native FFI (`flm-ffi`), and Web WASM (`flm-web`) so every frontend
//! uses the exact same Rust implementation for webpage ingestion (`wget`) and file previewing.

use serde::{Deserialize, Serialize};

use crate::{
    ast::{CodeLanguage, HighlightSpan, HighlightedLine, TokenKind},
    highlight::{highlight_cached, resolve_syntax},
};

/// Result of extracting clean reader-mode Markdown from an HTTP response body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedWebDocument {
    /// Original URL requested.
    pub url: String,
    /// Document title extracted from `<title>`, `<h1>`, or URL path.
    pub title: String,
    /// Sanitized `.md` workspace filename (e.g. `example_com_guide.md`).
    pub file_name: String,
    /// Reader-mode Markdown document with YAML frontmatter and source citation.
    pub markdown: String,
}

/// Infers a [`CodeLanguage`] from a filename or language token.
#[must_use]
pub fn infer_language_from_filename(filename_or_lang: &str) -> CodeLanguage {
    let trimmed = filename_or_lang.trim();
    if trimmed.is_empty() {
        return CodeLanguage::Plain;
    }
    let lower = trimmed.to_ascii_lowercase();
    let ext = lower
        .rsplit_once('.')
        .map_or(lower.as_str(), |(_, ext)| ext);
    if ext.is_empty() {
        return CodeLanguage::Plain;
    }
    CodeLanguage::Named(ext.to_owned())
}

/// Highlights a source file using bundled Sublime grammars or language-aware lexical rules.
///
/// Supports `Python`, `Rust`, `JavaScript`/`TypeScript`, `Bash`/`Shell`, `JSON`, `WGSL`/`GLSL`,
/// `C`/`C++`, `Go`, `Dart`, `Java`/`Kotlin`/`Swift`, `TOML`/`YAML`, `SQL`, and `HTML`/`CSS`.
#[must_use]
pub fn highlight_source_file(filename_or_lang: &str, code: &str) -> Vec<HighlightedLine> {
    let lang = infer_language_from_filename(filename_or_lang);
    let CodeLanguage::Named(ref token) = lang else {
        return highlight_cached(&CodeLanguage::Plain, code);
    };

    if matches!(token.as_str(), "latex" | "tex" | "math") {
        return crate::math::highlight_latex(code);
    }

    if resolve_syntax(token).is_some() {
        return highlight_cached(&lang, code);
    }

    match token.as_str() {
        "c" | "h" | "cpp" | "cc" | "cxx" | "hpp" | "hh" => {
            highlight_with_lex_rules(code, "//", CPP_KEYWORDS, CPP_TYPES)
        }
        "go" => highlight_with_lex_rules(code, "//", GO_KEYWORDS, GO_TYPES),
        "dart" | "java" | "kt" | "kts" | "kotlin" | "swift" => {
            highlight_with_lex_rules(code, "//", DART_JAVA_KEYWORDS, DART_JAVA_TYPES)
        }
        "toml" | "ini" | "cfg" | "yaml" | "yml" => {
            highlight_with_lex_rules(code, "#", CONFIG_KEYWORDS, CONFIG_TYPES)
        }
        "sql" => highlight_with_lex_rules(code, "--", SQL_KEYWORDS, SQL_TYPES),
        "css" | "scss" => highlight_with_lex_rules(code, "/*", CSS_KEYWORDS, CSS_TYPES),
        _ => highlight_with_lex_rules(code, "//", WGSL_KEYWORDS, WGSL_TYPES),
    }
}

const WGSL_KEYWORDS: &[&str] = &[
    "fn", "let", "var", "const", "struct", "if", "else", "for", "while", "loop", "return", "break",
    "continue", "switch", "case", "default", "enable", "override", "alias", "true", "false",
];

const WGSL_TYPES: &[&str] = &[
    "f32",
    "f16",
    "u32",
    "i32",
    "bool",
    "vec2",
    "vec3",
    "vec4",
    "vec2f",
    "vec3f",
    "vec4f",
    "vec2u",
    "vec3u",
    "vec4u",
    "mat2x2",
    "mat3x3",
    "mat4x4",
    "array",
    "atomic",
    "ptr",
    "storage",
    "uniform",
    "workgroup",
    "private",
    "function",
    "read",
    "read_write",
];

const CPP_KEYWORDS: &[&str] = &[
    "alignas",
    "alignof",
    "auto",
    "break",
    "case",
    "catch",
    "class",
    "const",
    "constexpr",
    "consteval",
    "continue",
    "default",
    "delete",
    "do",
    "else",
    "enum",
    "explicit",
    "extern",
    "false",
    "for",
    "friend",
    "goto",
    "if",
    "inline",
    "namespace",
    "new",
    "noexcept",
    "nullptr",
    "operator",
    "private",
    "protected",
    "public",
    "return",
    "sizeof",
    "static",
    "static_assert",
    "struct",
    "switch",
    "template",
    "this",
    "throw",
    "true",
    "try",
    "typedef",
    "typename",
    "union",
    "using",
    "virtual",
    "volatile",
    "while",
];

const CPP_TYPES: &[&str] = &[
    "void",
    "bool",
    "char",
    "short",
    "int",
    "long",
    "float",
    "double",
    "unsigned",
    "signed",
    "size_t",
    "ssize_t",
    "uint8_t",
    "uint16_t",
    "uint32_t",
    "uint64_t",
    "int8_t",
    "int16_t",
    "int32_t",
    "int64_t",
    "string",
    "vector",
    "map",
    "span",
    "optional",
    "unique_ptr",
    "shared_ptr",
];

const GO_KEYWORDS: &[&str] = &[
    "break",
    "case",
    "chan",
    "const",
    "continue",
    "default",
    "defer",
    "else",
    "fallthrough",
    "for",
    "func",
    "go",
    "goto",
    "if",
    "import",
    "interface",
    "map",
    "package",
    "range",
    "return",
    "select",
    "struct",
    "switch",
    "type",
    "var",
    "true",
    "false",
    "nil",
];

const GO_TYPES: &[&str] = &[
    "bool",
    "byte",
    "complex64",
    "complex128",
    "error",
    "float32",
    "float64",
    "int",
    "int8",
    "int16",
    "int32",
    "int64",
    "rune",
    "string",
    "uint",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "uintptr",
    "any",
];

const DART_JAVA_KEYWORDS: &[&str] = &[
    "abstract",
    "as",
    "assert",
    "async",
    "await",
    "break",
    "case",
    "catch",
    "class",
    "const",
    "continue",
    "covariant",
    "default",
    "deferred",
    "do",
    "else",
    "enum",
    "export",
    "extends",
    "extension",
    "external",
    "factory",
    "false",
    "final",
    "finally",
    "for",
    "fun",
    "get",
    "hide",
    "if",
    "implements",
    "import",
    "in",
    "interface",
    "is",
    "late",
    "library",
    "mixin",
    "new",
    "null",
    "on",
    "operator",
    "part",
    "private",
    "protected",
    "public",
    "required",
    "rethrow",
    "return",
    "sealed",
    "set",
    "show",
    "static",
    "super",
    "switch",
    "sync",
    "this",
    "throw",
    "true",
    "try",
    "typedef",
    "val",
    "var",
    "when",
    "while",
    "with",
    "yield",
];

const DART_JAVA_TYPES: &[&str] = &[
    "void",
    "bool",
    "int",
    "double",
    "num",
    "String",
    "Object",
    "Future",
    "Stream",
    "List",
    "Map",
    "Set",
    "Widget",
    "BuildContext",
    "StatelessWidget",
    "StatefulWidget",
    "State",
    "Color",
    "Key",
];

const CONFIG_KEYWORDS: &[&str] = &["true", "false", "null", "yes", "no", "on", "off"];
const CONFIG_TYPES: &[&str] = &[];

const SQL_KEYWORDS: &[&str] = &[
    "SELECT",
    "FROM",
    "WHERE",
    "INSERT",
    "INTO",
    "VALUES",
    "UPDATE",
    "SET",
    "DELETE",
    "CREATE",
    "TABLE",
    "INDEX",
    "VIEW",
    "DROP",
    "ALTER",
    "JOIN",
    "INNER",
    "LEFT",
    "RIGHT",
    "OUTER",
    "ON",
    "GROUP",
    "BY",
    "ORDER",
    "ASC",
    "DESC",
    "LIMIT",
    "OFFSET",
    "HAVING",
    "AS",
    "AND",
    "OR",
    "NOT",
    "NULL",
    "IS",
    "IN",
    "EXISTS",
    "DISTINCT",
    "PRIMARY",
    "KEY",
    "FOREIGN",
    "REFERENCES",
    "select",
    "from",
    "where",
    "insert",
    "into",
    "values",
    "update",
    "set",
    "delete",
    "create",
    "table",
    "join",
    "on",
    "group",
    "by",
    "order",
    "limit",
    "as",
    "and",
    "or",
    "not",
    "null",
];

const SQL_TYPES: &[&str] = &[
    "INTEGER",
    "INT",
    "BIGINT",
    "TEXT",
    "VARCHAR",
    "BOOLEAN",
    "REAL",
    "FLOAT",
    "DOUBLE",
    "BLOB",
    "TIMESTAMP",
    "JSON",
    "UUID",
    "integer",
    "int",
    "bigint",
    "text",
    "varchar",
    "boolean",
    "real",
    "float",
    "double",
    "blob",
    "timestamp",
];

const CSS_KEYWORDS: &[&str] = &[
    "display",
    "position",
    "flex",
    "grid",
    "color",
    "background",
    "border",
    "padding",
    "margin",
    "width",
    "height",
    "font-size",
    "font-weight",
    "align-items",
    "justify-content",
    "important",
];
const CSS_TYPES: &[&str] = &["px", "rem", "em", "vh", "vw", "rgb", "rgba", "hsl", "var"];

fn highlight_with_lex_rules(
    code: &str,
    comment_prefix: &str,
    keywords: &[&str],
    types: &[&str],
) -> Vec<HighlightedLine> {
    code.strip_suffix('\n')
        .unwrap_or(code)
        .split('\n')
        .map(|raw_line| {
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            if line.is_empty() {
                return HighlightedLine::default();
            }
            let mut spans = Vec::new();
            let comment_idx = line.find(comment_prefix);
            let (code_part, comment_part) = match comment_idx {
                Some(idx) => (&line[..idx], Some(&line[idx..])),
                None => (line, None),
            };
            tokenize_code_segment(code_part, keywords, types, &mut spans);
            if let Some(comment) = comment_part {
                spans.push(HighlightSpan::new(TokenKind::Comment, comment.to_owned()));
            }
            HighlightedLine { spans }
        })
        .collect()
}

fn tokenize_code_segment(
    segment: &str,
    keywords: &[&str],
    types: &[&str],
    spans: &mut Vec<HighlightSpan>,
) {
    let bytes = segment.as_bytes();
    let mut i = 0;
    while let Some(&b) = bytes.get(i) {
        if b == b'@' {
            let start = i;
            i += 1;
            while let Some(&c) = bytes.get(i)
                && (c.is_ascii_alphanumeric() || c == b'_')
            {
                i += 1;
            }
            if let Some(sub) = segment.get(start..i) {
                spans.push(HighlightSpan::new(TokenKind::Attribute, sub.to_owned()));
            }
        } else if b == b'"' {
            let start = i;
            i += 1;
            while let Some(&c) = bytes.get(i) {
                if c == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if c == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            if let Some(sub) = segment.get(start..i) {
                spans.push(HighlightSpan::new(TokenKind::String, sub.to_owned()));
            }
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while let Some(&c) = bytes.get(i)
                && (c.is_ascii_alphanumeric() || c == b'_')
            {
                i += 1;
            }
            let Some(word) = segment.get(start..i) else {
                break;
            };
            let next_non_space = bytes
                .get(i..)
                .and_then(|tail| tail.iter().copied().find(|c| !c.is_ascii_whitespace()));
            let kind = if keywords.contains(&word) {
                if word == "true" || word == "false" {
                    TokenKind::Constant
                } else {
                    TokenKind::Keyword
                }
            } else if types.contains(&word) {
                TokenKind::Type
            } else if next_non_space == Some(b'(') {
                TokenKind::Function
            } else {
                TokenKind::Plain
            };
            spans.push(HighlightSpan::new(kind, word.to_owned()));
        } else if b.is_ascii_digit() {
            let start = i;
            i += 1;
            while let Some(&c) = bytes.get(i)
                && (c.is_ascii_alphanumeric() || c == b'.' || c == b'_')
            {
                i += 1;
            }
            if let Some(sub) = segment.get(start..i) {
                spans.push(HighlightSpan::new(TokenKind::Number, sub.to_owned()));
            }
        } else {
            let start = i;
            let Some(ch) = segment.get(start..).and_then(|s| s.chars().next()) else {
                break;
            };
            i += ch.len_utf8();
            let kind = if "+-*/%=<>!&|^~:".contains(ch) {
                TokenKind::Operator
            } else if "(){}[].,;".contains(ch) {
                TokenKind::Punctuation
            } else {
                TokenKind::Plain
            };
            if let Some(last) = spans.last_mut()
                && last.kind == kind
            {
                last.text.push(ch);
            } else {
                spans.push(HighlightSpan::new(kind, ch.to_string()));
            }
        }
    }
}

const SAFE_FALLBACK_READER_URL: &str = "https://invalid.local";

fn sanitize_reader_source_url(raw_url: &str) -> String {
    let trimmed = raw_url.trim();
    let has_safe_http_scheme = trimmed
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        || trimmed
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case("https://"));
    if !has_safe_http_scheme
        || trimmed
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return SAFE_FALLBACK_READER_URL.to_owned();
    }
    let mut escaped = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        match ch {
            '(' => escaped.push_str("%28"),
            ')' => escaped.push_str("%29"),
            '[' => escaped.push_str("%5B"),
            ']' => escaped.push_str("%5D"),
            '"' => escaped.push_str("%22"),
            '\\' => escaped.push_str("%5C"),
            other => escaped.push(other),
        }
    }
    escaped
}

/// Extracts clean reader-mode Markdown from an HTML or plain-text response body.
#[must_use]
pub fn extract_reader_mode_markdown(url: &str, raw_body: &str) -> ExtractedWebDocument {
    let safe_url = sanitize_reader_source_url(url);
    let trimmed_body = raw_body.trim();
    let looks_like_html = trimmed_body.contains('<') && trimmed_body.contains('>');

    let title = if looks_like_html {
        extract_html_title(trimmed_body).unwrap_or_else(|| fallback_title_from_url(&safe_url))
    } else {
        fallback_title_from_url(&safe_url)
    };

    let body_markdown = if looks_like_html {
        html_to_markdown(trimmed_body)
    } else {
        trimmed_body.to_owned()
    };

    let file_name = build_file_name(&safe_url, &title);
    let host_label = extract_host_label(&safe_url);
    let normalized_body = if body_markdown.trim().is_empty() {
        "_No readable text content found on page._".to_owned()
    } else {
        body_markdown.trim().to_owned()
    };

    let markdown = format!(
        "---\nsource: \"{safe_url}\"\n---\n\n# {title}\n\n[Source: {host_label}]({safe_url})\n\n{normalized_body}\n"
    );

    ExtractedWebDocument {
        url: safe_url,
        title,
        file_name,
        markdown,
    }
}

const fn is_ascii_tag_boundary(byte: Option<u8>) -> bool {
    matches!(byte, Some(b'>' | b'/' | b' ' | b'\t' | b'\n' | b'\r'))
}

fn find_ascii_open_tag(bytes: &[u8], from: usize, tag: &[u8]) -> Option<(usize, usize)> {
    let mut i = from;
    while i + 1 + tag.len() <= bytes.len() {
        if bytes.get(i) == Some(&b'<')
            && bytes
                .get(i + 1..i + 1 + tag.len())
                .is_some_and(|s| s.eq_ignore_ascii_case(tag))
            && is_ascii_tag_boundary(bytes.get(i + 1 + tag.len()).copied())
        {
            let tail = bytes.get(i + 1 + tag.len()..)?;
            let rel_gt = tail.iter().position(|&b| b == b'>')?;
            return Some((i, i + 1 + tag.len() + rel_gt + 1));
        }
        i += 1;
    }
    None
}

fn find_ascii_close_tag(bytes: &[u8], from: usize, tag: &[u8]) -> Option<(usize, usize)> {
    let mut i = from;
    while i + 2 + tag.len() < bytes.len() {
        if bytes.get(i) == Some(&b'<')
            && bytes.get(i + 1) == Some(&b'/')
            && bytes
                .get(i + 2..i + 2 + tag.len())
                .is_some_and(|s| s.eq_ignore_ascii_case(tag))
        {
            let mut j = i + 2 + tag.len();
            while bytes
                .get(j)
                .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
            {
                j += 1;
            }
            if bytes.get(j) == Some(&b'>') {
                return Some((i, j + 1));
            }
        }
        i += 1;
    }
    None
}

fn extract_html_title(html: &str) -> Option<String> {
    if let Some(title) = extract_tag_inner_text(html, "title") {
        let cleaned = decode_html_entities(&strip_all_tags(&title));
        let single_line = collapse_whitespace(&cleaned);
        if !single_line.is_empty() {
            return Some(single_line);
        }
    }
    if let Some(h1) = extract_tag_inner_text(html, "h1") {
        let cleaned = decode_html_entities(&strip_all_tags(&h1));
        let single_line = collapse_whitespace(&cleaned);
        if !single_line.is_empty() {
            return Some(single_line);
        }
    }
    None
}

fn extract_tag_inner_text(html: &str, tag: &str) -> Option<String> {
    let bytes = html.as_bytes();
    let tag_bytes = tag.as_bytes();
    let (_open_start, after_open) = find_ascii_open_tag(bytes, 0, tag_bytes)?;
    let (end_tag, _close_end) = find_ascii_close_tag(bytes, after_open, tag_bytes)?;
    html.get(after_open..end_tag).map(str::to_owned)
}

fn remove_tag_blocks(text: String, tag: &str) -> String {
    let bytes = text.as_bytes();
    let tag_bytes = tag.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut last_copy = 0usize;
    let mut cursor = 0usize;

    while let Some((open_start, after_open)) = find_ascii_open_tag(bytes, cursor, tag_bytes) {
        if let Some((_close_start, close_end)) = find_ascii_close_tag(bytes, after_open, tag_bytes)
        {
            if let Some(prefix) = text.get(last_copy..open_start) {
                out.push_str(prefix);
            }
            out.push('\n');
            cursor = close_end;
            last_copy = close_end;
        } else {
            if let Some(prefix) = text.get(last_copy..open_start) {
                out.push_str(prefix);
            }
            return out;
        }
    }
    if last_copy == 0 {
        return text;
    }
    if let Some(tail) = text.get(last_copy..) {
        out.push_str(tail);
    }
    out
}

fn html_to_markdown(html: &str) -> String {
    let mut working = html.to_owned();
    for noisy_tag in [
        "script", "style", "noscript", "svg", "nav", "footer", "aside",
    ] {
        working = remove_tag_blocks(working, noisy_tag);
    }

    // Prefer <article> or <main> when available.
    if let Some(article) = extract_tag_inner_text(&working, "article")
        && article.trim().len() >= 64
    {
        working = article;
    } else if let Some(main_body) = extract_tag_inner_text(&working, "main")
        && main_body.trim().len() >= 64
    {
        working = main_body;
    }

    // Convert structural tags to markdown markers before stripping remaining HTML tags.
    for (level, prefix) in [
        ("h1", "\n\n# "),
        ("h2", "\n\n## "),
        ("h3", "\n\n### "),
        ("h4", "\n\n#### "),
        ("h5", "\n\n##### "),
        ("h6", "\n\n###### "),
    ] {
        working = replace_enclosing_tag(&working, level, prefix, "\n\n");
    }
    working = replace_enclosing_tag(&working, "li", "\n- ", "");
    working = replace_enclosing_tag(&working, "pre", "\n\n```\n", "\n```\n\n");
    working = replace_enclosing_tag(&working, "code", "`", "`");
    working = replace_enclosing_tag(&working, "strong", "**", "**");
    working = replace_enclosing_tag(&working, "b", "**", "**");
    working = replace_enclosing_tag(&working, "em", "*", "*");
    working = replace_enclosing_tag(&working, "i", "*", "*");
    working = replace_enclosing_tag(&working, "p", "\n\n", "\n\n");

    let stripped = strip_all_tags(&working);
    let decoded = decode_html_entities(&stripped);

    let mut lines = Vec::new();
    let mut blank_run = 0usize;
    for raw_line in decoded.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !lines.is_empty() {
                lines.push(String::new());
            }
        } else {
            blank_run = 0;
            lines.push(trimmed.to_owned());
        }
    }
    lines.join("\n").trim().to_owned()
}

fn replace_enclosing_tag(
    input: &str,
    tag: &str,
    open_replacement: &str,
    close_replacement: &str,
) -> String {
    let bytes = input.as_bytes();
    let tag_bytes = tag.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut last_copy = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes.get(i) == Some(&b'<') {
            if bytes.get(i + 1) == Some(&b'/')
                && bytes
                    .get(i + 2..i + 2 + tag_bytes.len())
                    .is_some_and(|s| s.eq_ignore_ascii_case(tag_bytes))
            {
                let mut j = i + 2 + tag_bytes.len();
                while bytes
                    .get(j)
                    .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
                {
                    j += 1;
                }
                if bytes.get(j) == Some(&b'>') {
                    if let Some(prefix) = input.get(last_copy..i) {
                        out.push_str(prefix);
                    }
                    out.push_str(close_replacement);
                    i = j + 1;
                    last_copy = i;
                    continue;
                }
            } else if bytes
                .get(i + 1..i + 1 + tag_bytes.len())
                .is_some_and(|s| s.eq_ignore_ascii_case(tag_bytes))
                && matches!(
                    bytes.get(i + 1 + tag_bytes.len()).copied(),
                    Some(b'>' | b' ' | b'\t' | b'\n' | b'\r')
                )
                && let Some(tail) = bytes.get(i + 1 + tag_bytes.len()..)
            {
                let Some(rel_gt) = tail.iter().position(|&b| b == b'>') else {
                    break;
                };
                let open_end = i + 1 + tag_bytes.len() + rel_gt + 1;
                if let Some(prefix) = input.get(last_copy..i) {
                    out.push_str(prefix);
                }
                out.push_str(open_replacement);
                i = open_end;
                last_copy = i;
                continue;
            }
        }
        i += 1;
    }

    if last_copy == 0 {
        return input.to_owned();
    }
    if let Some(tail) = input.get(last_copy..) {
        out.push_str(tail);
    }
    out
}

fn strip_all_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn decode_html_entities(input: &str) -> String {
    input
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&mdash;", "—")
        .replace("&ndash;", "–")
}

fn collapse_whitespace(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn extract_host_label(url: &str) -> String {
    let after_scheme = url.split_once("://").map_or(url, |(_, rest)| rest);
    let host = after_scheme.split('/').next().unwrap_or(url).trim();
    if host.is_empty() {
        url.to_owned()
    } else {
        host.to_owned()
    }
}

fn fallback_title_from_url(url: &str) -> String {
    let after_scheme = url.split_once("://").map_or(url, |(_, rest)| rest);
    let without_query = after_scheme
        .split(['?', '#'])
        .next()
        .unwrap_or(after_scheme);
    let mut parts = without_query.split('/').filter(|s| !s.is_empty());
    let host = parts.next().unwrap_or("webpage");
    let last_seg = parts.next_back();
    match last_seg {
        Some(seg) if !seg.is_empty() => format!("{host} — {seg}"),
        _ => host.to_owned(),
    }
}

fn build_file_name(url: &str, title: &str) -> String {
    let host = extract_host_label(url);
    let raw = format!("{host}_{title}").to_ascii_lowercase();
    let mut slug = String::new();
    let mut prev_underscore = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            prev_underscore = false;
        } else if !prev_underscore && !slug.is_empty() {
            slug.push('_');
            prev_underscore = true;
        }
    }
    let trimmed = slug.trim_matches('_');
    let base = if trimmed.is_empty() {
        "fetched_page"
    } else if trimmed.len() > 48 {
        trimmed[..48].trim_end_matches('_')
    } else {
        trimmed
    };
    format!("{base}.md")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_reader_markdown_from_html_and_strips_scripts() {
        let html = "
            <html><title>Rust Async Guide</title><script>evil()</script></head>
              <body>
                <nav>Skip nav</nav>
                <article>
                  <h1>Rust Async Guide</h1>
                  <p>Use <code>tokio::spawn</code> for background tasks.</p>
                </article>
              </body>
            </html>
        ";
        let doc = extract_reader_mode_markdown("https://docs.rs/tokio", html);
        assert_eq!(doc.title, "Rust Async Guide");
        assert!(
            std::path::Path::new(&doc.file_name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
        );
        assert!(doc.markdown.contains("# Rust Async Guide"));
        assert!(doc.markdown.contains("`tokio::spawn`"));
        assert!(!doc.markdown.contains("evil()"));
        assert!(!doc.markdown.contains("Skip nav"));
    }

    #[test]
    fn highlights_wgsl_and_rust_files_into_semantic_tokens() {
        let wgsl = include_str!("../shaders/reader_highlight_fixture.wgsl");
        let lines = highlight_source_file("kernel.wgsl", wgsl);
        assert_eq!(lines.len(), 4);
        assert!(
            lines[0]
                .spans
                .iter()
                .any(|s| s.kind == TokenKind::Attribute)
        );
        assert!(lines[1].spans.iter().any(|s| s.kind == TokenKind::Keyword));
        assert!(lines[2].spans.iter().any(|s| s.kind == TokenKind::Type));
        assert!(lines[2].spans.iter().any(|s| s.kind == TokenKind::Comment));
    }
}
