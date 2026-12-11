//! Context-guarded auto-linkification pass and [`WorkspaceFileSet`] validator.
//!
//! Scans [`MdInline::Text`] nodes and eligible single-token [`MdInline::Code`] spans inside an
//! [`MdDocument`] (or slice of [`MdBlock`]s) and promotes recognized references into
//! [`MdInline::ResourceLink`] with strongly-typed [`ResourceLinkKind`](crate::ast::ResourceLinkKind) payloads:
//!
//! * Workspace and relative file paths with optional `:line(:col)` or `#Lstart(-Lend)` anchors
//!   (`crates/flm-agent/src/lib.rs:42:10`, `file.rs#L10-L20`).
//! * `rustc` diagnostic locations (`--> path:18:5`) and Python tracebacks (`File "a.py", line 7`).
//! * External `http://` and `https://` URLs with balanced parentheses
//!   (`https://en.wikipedia.org/wiki/Rust_(programming_language)`) and sentence punctuation
//!   trimming.
//! * Terminal block references (`#b_12`, `terminal://...`), tool call references (`#call_3`,
//!   `tool://...`), Python executions (`python://...`, `#py_1`), artifacts (`artifact://...`),
//!   and qualified code symbols (`ChatApp::send_message`).
//!
//! Existing [`MdInline::Link`], [`MdInline::Image`], [`MdInline::ResourceLink`],
//! [`MdBlock::CodeBlock`], and [`MdBlock::Html`] nodes are never mutated.

mod recognizers;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};

use recognizers::{
    classify_code_span, classify_token, try_match_python_traceback, try_match_rustc_span,
};

use crate::ast::{MdBlock, MdDocument, MdInline};

const HTTPS_SCHEME: &str = "https://";
const HTTP_SCHEME: &str = "http://";
const TERMINAL_SCHEME: &str = "terminal://";
const TOOL_SCHEME: &str = "tool://";
const PYTHON_SCHEME: &str = "python://";
const ARTIFACT_SCHEME: &str = "artifact://";
const SYMBOL_SCHEME: &str = "symbol://";

const RUSTC_ARROW_PREFIX: &str = "--> ";
const PYTHON_FILE_PREFIX: &str = "File \"";
const PYTHON_LINE_MIDFIX: &str = "\", line ";

const HASH_BLOCK_PREFIX: &str = "#b_";
const HASH_BLOCK_LONG_PREFIX: &str = "#block_";
const HASH_CALL_PREFIX: &str = "#call_";
const HASH_PYTHON_PREFIX: &str = "#py_";
const HASH_EXEC_PREFIX: &str = "#exec_";
const HASH_ARTIFACT_PREFIX: &str = "#art_";

const OPENING_PROSE_DELIMITERS: &[char] = &['(', '[', '{', '<', '"', '\''];
const DEFAULT_MODULE_PREFIX: &str = "flm_";
const ROOT_SLASH: &str = "/";
const DOT_SLASH_PREFIX: &str = "./";

const LOCALHOST_HOSTS: &[&str] = &["localhost", "127.0.0.1", "0.0.0.0", "[::1]"];

const RECOGNIZED_EXTENSIONS: &[&str] = &[
    "rs", "py", "dart", "md", "toml", "json", "yaml", "yml", "ts", "tsx", "js", "jsx", "c", "cc",
    "cpp", "h", "hpp", "wgsl", "sh", "bash", "zsh", "html", "css", "proto", "sql", "lock", "txt",
    "go", "java", "kt", "swift", "rb", "zig", "cu", "cuh", "mlir",
];

const KNOWN_ROOT_PREFIXES: &[&str] = &[
    "crates/", "src/", "app/", "docs/", "tests/", "benches/", "scripts/", "prompts/", "models/",
    "./", "../", "/",
];

/// Validated set of workspace file paths for zero-false-positive bare filename resolution.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkspaceFileSet {
    exact_paths: HashSet<String>,
    basename_to_path: HashMap<String, Option<String>>,
    workspace_root: Option<String>,
    strict_paths: bool,
}

impl WorkspaceFileSet {
    /// Creates an empty workspace file set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a [`WorkspaceFileSet`] from an iterator of workspace-relative paths.
    #[must_use]
    pub fn from_paths<I, S>(paths: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut set = Self::new();
        for path in paths {
            set.insert(path);
        }
        set
    }

    /// Attaches an absolute workspace root directory used when formatting resolved paths.
    #[must_use]
    pub fn with_workspace_root(mut self, root: impl Into<String>) -> Self {
        let raw = root.into();
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let clean = trimmed.trim_end_matches('/');
            self.workspace_root = Some(if clean.is_empty() {
                ROOT_SLASH.to_owned()
            } else {
                clean.to_owned()
            });
        }
        self
    }

    /// Configures whether paths with directory separators must also be registered in `exact_paths`.
    #[must_use]
    pub const fn with_strict_paths(mut self, strict: bool) -> Self {
        self.strict_paths = strict;
        self
    }

    /// Inserts a workspace path into the validator set.
    pub fn insert(&mut self, path: impl Into<String>) {
        let raw = path.into();
        let normalized = normalize_rel_path(&raw);
        if normalized.is_empty() {
            return;
        }
        let basename = normalized
            .rsplit('/')
            .next()
            .unwrap_or(normalized)
            .to_owned();
        self.basename_to_path
            .entry(basename)
            .and_modify(|existing| {
                if existing.as_deref() != Some(normalized) {
                    *existing = None;
                }
            })
            .or_insert_with(|| Some(normalized.to_owned()));
        self.exact_paths.insert(normalized.to_owned());
    }

    /// Returns `true` if `path` (or its unique basename) is registered in the workspace set.
    #[must_use]
    pub fn contains(&self, path: &str) -> bool {
        self.resolve(path).is_some()
    }

    /// Returns the number of registered workspace paths.
    #[must_use]
    pub fn len(&self) -> usize {
        self.exact_paths.len()
    }

    /// Returns `true` when no paths have been inserted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.exact_paths.is_empty()
    }

    /// Returns the configured workspace root, if any.
    #[must_use]
    pub fn workspace_root(&self) -> Option<&str> {
        self.workspace_root.as_deref()
    }

    /// Resolves `raw_path` against registered workspace files, returning the canonical path when
    /// verified.
    #[must_use]
    pub fn resolve(&self, raw_path: &str) -> Option<String> {
        let normalized = normalize_rel_path(raw_path);
        if normalized.is_empty() {
            return None;
        }
        if self.exact_paths.contains(normalized) {
            return Some(self.join_root(normalized));
        }
        if let Some(root) = &self.workspace_root
            && let Some(stripped) = raw_path.strip_prefix(root.as_str())
            && let Some(after_slash) = if root == ROOT_SLASH {
                Some(stripped)
            } else {
                stripped.strip_prefix('/')
            }
        {
            let rel = normalize_rel_path(after_slash);
            if self.exact_paths.contains(rel) {
                return Some(self.join_root(rel));
            }
        }
        if !normalized.contains('/')
            && let Some(Some(unique_rel)) = self.basename_to_path.get(normalized)
        {
            return Some(self.join_root(unique_rel));
        }
        None
    }

    fn join_root(&self, rel_path: &str) -> String {
        if rel_path.starts_with('/') {
            return rel_path.to_owned();
        }
        match &self.workspace_root {
            Some(root) if root == ROOT_SLASH => format!("/{rel_path}"),
            Some(root) => format!("{root}/{rel_path}"),
            None => format!("/{rel_path}"),
        }
    }
}

/// Toggle flags for code-entity and trajectory resource recognizers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntityRecognizers {
    /// Whether to auto-link `Type::method` symbols.
    pub symbols: bool,
    /// Whether to auto-link terminal blocks (`#b_12`), tool calls (`#call_3`), Python executions, and artifacts.
    pub resources: bool,
}

impl Default for EntityRecognizers {
    fn default() -> Self {
        Self {
            symbols: true,
            resources: true,
        }
    }
}

/// Configuration for [`linkify_blocks`] and [`linkify_document`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkifierConfig {
    /// Optional set of known workspace files for strict bare-filename verification.
    pub workspace_files: Option<WorkspaceFileSet>,
    /// Optional workspace root prefix for resolving relative file paths when `workspace_files` is `None`.
    pub workspace_root: Option<String>,
    /// Whether to promote single-token [`MdInline::Code`] spans matching verified files or `Type::method` symbols.
    pub promote_code_spans: bool,
    /// Whether to auto-link `http://` and `https://` URLs.
    pub linkify_urls: bool,
    /// Whether to auto-link file paths, `rustc` spans, and Python tracebacks.
    pub linkify_files: bool,
    /// Code-entity (`Type::method`) and trajectory resource (`#b_12`, `#call_3`) toggles.
    pub entities: EntityRecognizers,
    /// Additional lowercase crate/module prefixes recognized as Rust symbol roots (e.g. `["flm_", "my_crate"]`).
    pub module_prefixes: Vec<String>,
}

impl Default for LinkifierConfig {
    fn default() -> Self {
        Self {
            workspace_files: None,
            workspace_root: None,
            promote_code_spans: true,
            linkify_urls: true,
            linkify_files: true,
            entities: EntityRecognizers::default(),
            module_prefixes: vec![DEFAULT_MODULE_PREFIX.to_owned()],
        }
    }
}

impl LinkifierConfig {
    /// Creates the default linkifier configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the [`WorkspaceFileSet`] used to verify bare filenames and resolve relative paths.
    #[must_use]
    pub fn with_workspace_files(mut self, files: WorkspaceFileSet) -> Self {
        if self.workspace_root.is_none() {
            self.workspace_root.clone_from(&files.workspace_root);
        }
        self.workspace_files = Some(files);
        self
    }

    /// Sets the workspace root directory used to resolve relative paths.
    #[must_use]
    pub fn with_workspace_root(mut self, root: impl Into<String>) -> Self {
        let raw = root.into();
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let clean = trimmed.trim_end_matches('/');
            self.workspace_root = Some(if clean.is_empty() {
                ROOT_SLASH.to_owned()
            } else {
                clean.to_owned()
            });
        }
        self
    }

    /// Overrides the recognized crate/module prefixes for Rust symbol auto-linkification.
    #[must_use]
    pub fn with_module_prefixes<I, S>(mut self, prefixes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.module_prefixes = prefixes.into_iter().map(Into::into).collect();
        self
    }

    /// Resolves a file path according to the configured [`WorkspaceFileSet`] and `workspace_root`.
    #[must_use]
    pub fn resolve_path(&self, raw_path: &str) -> Option<String> {
        if let Some(files) = &self.workspace_files
            && let Some(resolved) = files.resolve(raw_path)
        {
            return Some(resolved);
        }
        let clean = normalize_rel_path(raw_path);
        if clean.is_empty() {
            return None;
        }
        if raw_path.starts_with('/') {
            return Some(raw_path.to_owned());
        }
        match &self.workspace_root {
            Some(root) if root == ROOT_SLASH => Some(format!("/{clean}")),
            Some(root) => Some(format!("{root}/{clean}")),
            None => Some(format!("/{clean}")),
        }
    }
}

/// Enriches `doc` in place by running [`linkify_blocks`] across all top-level blocks.
#[must_use]
pub fn linkify_document(mut doc: MdDocument, cfg: &LinkifierConfig) -> MdDocument {
    linkify_blocks(&mut doc.blocks, cfg);
    doc
}

/// Walks `blocks` and promotes candidate inline text and single-token code spans into [`MdInline::ResourceLink`].
///
/// Context guard: never mutates inside existing [`MdInline::Link`] or [`MdInline::Image`] nodes.
pub fn linkify_blocks(blocks: &mut [MdBlock], cfg: &LinkifierConfig) {
    for block in blocks {
        match block {
            MdBlock::Paragraph { inlines } | MdBlock::Heading { inlines, .. } => {
                linkify_inlines(inlines, cfg);
            }
            MdBlock::BlockQuote { blocks: nested } => {
                linkify_blocks(nested, cfg);
            }
            MdBlock::List { items, .. } => {
                for item in items {
                    linkify_blocks(&mut item.blocks, cfg);
                }
            }
            MdBlock::Table { header, rows, .. } => {
                for cell in header {
                    linkify_inlines(cell, cfg);
                }
                for row in rows {
                    for cell in row {
                        linkify_inlines(cell, cfg);
                    }
                }
            }
            MdBlock::CodeBlock { .. }
            | MdBlock::Math { .. }
            | MdBlock::ThematicBreak
            | MdBlock::Html { .. } => {}
        }
    }
}

/// Walks an inline list and linkifies [`MdInline::Text`] and eligible [`MdInline::Code`] nodes.
pub fn linkify_inlines(inlines: &mut Vec<MdInline>, cfg: &LinkifierConfig) {
    let original = std::mem::take(inlines);
    let mut out = Vec::with_capacity(original.len());
    for inline in original {
        match inline {
            MdInline::Text(text) => {
                scan_text_into_inlines(&text, cfg, &mut out);
            }
            MdInline::Code(code) => {
                if cfg.promote_code_spans
                    && let Some((kind, label)) = classify_code_span(&code, cfg)
                {
                    out.push(MdInline::ResourceLink {
                        kind,
                        label,
                        raw_text: code,
                    });
                } else {
                    out.push(MdInline::Code(code));
                }
            }
            MdInline::Emphasis(mut children) => {
                linkify_inlines(&mut children, cfg);
                out.push(MdInline::Emphasis(children));
            }
            MdInline::Strong(mut children) => {
                linkify_inlines(&mut children, cfg);
                out.push(MdInline::Strong(children));
            }
            MdInline::Strikethrough(mut children) => {
                linkify_inlines(&mut children, cfg);
                out.push(MdInline::Strikethrough(children));
            }
            unchanged @ (MdInline::Link { .. }
            | MdInline::Image { .. }
            | MdInline::Math { .. }
            | MdInline::ResourceLink { .. }
            | MdInline::SoftBreak
            | MdInline::HardBreak
            | MdInline::TaskMarker(_)) => {
                out.push(unchanged);
            }
        }
    }
    *inlines = out;
}

fn push_plain_text(out: &mut Vec<MdInline>, slice: &str) {
    if slice.is_empty() {
        return;
    }
    if let Some(MdInline::Text(prev)) = out.last_mut() {
        prev.push_str(slice);
    } else {
        out.push(MdInline::Text(slice.to_owned()));
    }
}

fn scan_text_into_inlines(text: &str, cfg: &LinkifierConfig, out: &mut Vec<MdInline>) {
    let mut cursor = 0usize;
    let mut plain_start = 0usize;

    while let Some(rest) = text.get(cursor..) {
        let Some(ch) = rest.chars().next() else {
            break;
        };

        let at_start_boundary = is_valid_token_start(text, cursor, out);

        if cfg.linkify_files
            && at_start_boundary
            && let Some((span_len, kind, label)) =
                try_match_python_traceback(rest, cfg).or_else(|| try_match_rustc_span(rest, cfg))
            && let Some(raw_slice) = text.get(cursor..cursor + span_len)
        {
            if let Some(plain) = text.get(plain_start..cursor) {
                push_plain_text(out, plain);
            }
            out.push(MdInline::ResourceLink {
                kind,
                label,
                raw_text: raw_slice.to_owned(),
            });
            cursor += span_len;
            plain_start = cursor;
            continue;
        }

        if ch.is_whitespace() || OPENING_PROSE_DELIMITERS.contains(&ch) {
            cursor += ch.len_utf8();
            continue;
        }

        if at_start_boundary {
            let is_url = rest.starts_with(HTTPS_SCHEME) || rest.starts_with(HTTP_SCHEME);
            let token_len = find_token_end(rest, is_url);
            if token_len > 0
                && let Some(raw_token) = rest.get(..token_len)
            {
                let trimmed = trim_candidate_punctuation(raw_token);
                if !trimmed.is_empty()
                    && let Some((kind, label)) = classify_token(trimmed, cfg)
                {
                    if let Some(plain) = text.get(plain_start..cursor) {
                        push_plain_text(out, plain);
                    }
                    let match_len = trimmed.len();
                    out.push(MdInline::ResourceLink {
                        kind,
                        label,
                        raw_text: trimmed.to_owned(),
                    });
                    cursor += match_len;
                    plain_start = cursor;
                    continue;
                }
                cursor += token_len;
                continue;
            }
        }

        cursor += ch.len_utf8();
    }

    if let Some(tail) = text.get(plain_start..) {
        push_plain_text(out, tail);
    }
}

fn is_valid_token_start(text: &str, cursor: usize, out: &[MdInline]) -> bool {
    let prev = if cursor > 0 {
        text.get(..cursor).and_then(|s| s.chars().next_back())
    } else {
        match out.last() {
            Some(MdInline::Text(prev_text)) => prev_text.chars().next_back(),
            Some(MdInline::ResourceLink { raw_text, .. }) => raw_text.chars().next_back(),
            _ => None,
        }
    };
    let Some(ch) = prev else {
        return true;
    };
    ch.is_whitespace() || OPENING_PROSE_DELIMITERS.contains(&ch)
}

pub(super) fn find_token_end(rest: &str, is_url: bool) -> usize {
    for (idx, ch) in rest.char_indices() {
        if ch.is_whitespace() || matches!(ch, '<' | '>' | '"' | '\'') {
            return idx;
        }
        if !is_url && matches!(ch, '(' | '[') {
            return idx;
        }
    }
    rest.len()
}

#[derive(Debug, Default, Clone, Copy)]
struct DelimiterBalance {
    open_paren: usize,
    close_paren: usize,
    open_bracket: usize,
    close_bracket: usize,
    open_brace: usize,
    close_brace: usize,
}

impl DelimiterBalance {
    fn count(bytes: &[u8]) -> Self {
        let mut bal = Self::default();
        for &b in bytes {
            match b {
                b'(' => bal.open_paren += 1,
                b')' => bal.close_paren += 1,
                b'[' => bal.open_bracket += 1,
                b']' => bal.close_bracket += 1,
                b'{' => bal.open_brace += 1,
                b'}' => bal.close_brace += 1,
                _ => {}
            }
        }
        bal
    }
}

#[inline]
const fn is_sentence_punct_byte(byte: u8) -> bool {
    matches!(byte, b'.' | b',' | b';' | b':' | b'!' | b'?')
}

#[inline]
const fn is_closing_delim_byte(byte: u8) -> bool {
    matches!(byte, b')' | b']' | b'}')
}

/// Strips trailing sentence punctuation and unmatched closing delimiters from a candidate token.
///
/// Preserves balanced parentheses inside URLs like `https://en.wikipedia.org/wiki/Rust_(programming_language)`.
#[must_use]
pub fn trim_candidate_punctuation(candidate: &str) -> &str {
    let bytes = candidate.as_bytes();
    let Some(&last_initial) = bytes.last() else {
        return candidate;
    };
    if !is_sentence_punct_byte(last_initial) && !is_closing_delim_byte(last_initial) {
        return candidate;
    }

    let mut end = bytes.len();
    while let Some(&b) = end.checked_sub(1).and_then(|idx| bytes.get(idx)) {
        if is_sentence_punct_byte(b) {
            end -= 1;
        } else {
            break;
        }
    }

    let Some(&after_punct) = end.checked_sub(1).and_then(|idx| bytes.get(idx)) else {
        return "";
    };
    if !is_closing_delim_byte(after_punct) {
        return candidate.get(..end).unwrap_or("");
    }

    let mut bal = DelimiterBalance::count(bytes.get(..end).unwrap_or(&[]));
    while let Some(&b) = end.checked_sub(1).and_then(|idx| bytes.get(idx)) {
        match b {
            b'.' | b',' | b';' | b':' | b'!' | b'?' => {
                end -= 1;
            }
            b')' if bal.close_paren > bal.open_paren => {
                bal.close_paren -= 1;
                end -= 1;
            }
            b']' if bal.close_bracket > bal.open_bracket => {
                bal.close_bracket -= 1;
                end -= 1;
            }
            b'}' if bal.close_brace > bal.open_brace => {
                bal.close_brace -= 1;
                end -= 1;
            }
            _ => break,
        }
    }

    candidate.get(..end).unwrap_or("")
}

pub(super) fn normalize_rel_path(path: &str) -> &str {
    let mut current = path.trim();
    while let Some(stripped) = current.strip_prefix(DOT_SLASH_PREFIX) {
        current = stripped;
    }
    current.trim_start_matches('/')
}
