//! Semantic & structural symbol-indexed repository search tool (`codesearch`, `L130.B.1`).
//!
//! Provides AST/symbol-aware code search alongside `grep`, extracting definitions
//! (`fn`, `struct`, `enum`, `trait`, `impl`, `class`, `interface`, `type`, `const`, `def`, `func`)
//! and ranking matches by symbol name similarity, token overlap, kind filter, and signature context.

use std::{fs, path::Path};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    tools::fs::FsSandbox,
};

/// Canonical wire name for `CodeSearchTool` (`L130.B.1`).
pub const TOOL_NAME_CODESEARCH: &str = "codesearch";

/// Default maximum number of ranked symbol hits returned by `codesearch`.
pub const DEFAULT_CODESEARCH_LIMIT: usize = 20;

/// Maximum file size in bytes scanned by `codesearch` (`1 MiB`).
pub const MAX_CODESEARCH_FILE_BYTES: u64 = 1_048_576;

/// Structural symbol category recognized by [`CodeSearchTool`] (`L130.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CodeSearchSymbolKind {
    /// Function or method definition (`fn`, `def`, `func`, `function`).
    Function,
    /// Struct or class definition (`struct`, `class`).
    StructOrClass,
    /// Enum definition (`enum`).
    Enum,
    /// Trait or interface definition (`trait`, `interface`, `mixin`).
    TraitOrInterface,
    /// Type alias or constant (`type`, `const`, `static`).
    TypeOrConst,
    /// Module or namespace (`mod`, `package`, `namespace`).
    Module,
}

/// Arguments for [`CodeSearchTool`] (`codesearch`, `L130.B.1`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CodeSearchArgs {
    /// Natural-language or symbol query string (e.g. `"PostEditPipeline"`, `"fuzzy cascade"`, `"fn execute"`).
    pub query: String,
    /// Optional subpath within the workspace sandbox to scope the search.
    #[serde(default)]
    pub path: Option<String>,
    /// Optional filter restricting hits to a specific [`CodeSearchSymbolKind`].
    #[serde(default)]
    pub symbol_kind: Option<CodeSearchSymbolKind>,
    /// Maximum number of ranked results to return (defaults to [`DEFAULT_CODESEARCH_LIMIT`]).
    #[serde(default)]
    pub max_results: Option<usize>,
}

/// Single ranked symbol/snippet hit returned by [`CodeSearchTool`] (`L130.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CodeSearchHit {
    /// Relative workspace path of the file containing the symbol.
    pub path: String,
    /// 1-based starting line number of the symbol definition.
    pub line: usize,
    /// 1-based ending line number of the extracted snippet.
    pub end_line: usize,
    /// Extracted identifier of the symbol.
    pub symbol_name: String,
    /// Structural category of the symbol.
    pub symbol_kind: CodeSearchSymbolKind,
    /// Declaration signature line.
    pub signature: String,
    /// Multi-line body preview snippet.
    pub snippet: String,
    /// Relevance score (`0.0..=100.0`).
    pub score: f64,
}

/// Structured result payload returned by [`CodeSearchTool`] (`L130.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CodeSearchResult {
    /// Query executed.
    pub query: String,
    /// Ranked symbol hits.
    pub hits: Vec<CodeSearchHit>,
    /// Total number of workspace files scanned.
    pub files_scanned: usize,
}

/// Semantic and structural symbol code search tool (`codesearch`, `L130.B.1`).
#[derive(Debug, Clone)]
pub struct CodeSearchTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl CodeSearchTool {
    /// Creates a new [`CodeSearchTool`] bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_codesearch_description())
                .with_idempotent(true);
        Self { spec, sandbox }
    }
}

crate::impl_stateful_llm_tool!(
    CodeSearchTool,
    CodeSearchArgs,
    TOOL_NAME_CODESEARCH,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_codesearch_description
);

impl Tool for CodeSearchTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let parsed = CodeSearchArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("invalid codesearch arguments: {err}"),
        })?;
        let query = parsed.query.trim();
        if query.is_empty() {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "query cannot be empty".to_owned(),
            });
        }

        let search_root = match parsed.path.as_deref() {
            Some(rel) if !rel.trim().is_empty() => {
                self.sandbox.resolve_read_path(self.name(), rel)?
            }
            _ => self.sandbox.root().to_path_buf(),
        };

        let mut files_scanned = 0usize;
        let mut hits = Vec::new();
        let search_query = CodeSearchQuery::new(self.sandbox.root(), query, parsed.symbol_kind);
        collect_symbol_hits_recursive(
            &search_query,
            &search_root,
            0,
            &mut files_scanned,
            &mut hits,
        );

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.path.cmp(&b.path))
                .then_with(|| a.line.cmp(&b.line))
        });
        let limit = parsed
            .max_results
            .unwrap_or(DEFAULT_CODESEARCH_LIMIT)
            .max(1);
        hits.truncate(limit);

        let res = CodeSearchResult {
            query: query.to_owned(),
            hits,
            files_scanned,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing codesearch result: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        let res = self.execute_sync(args);
        Box::pin(std::future::ready(res))
    }
}

const MAX_CODESEARCH_DEPTH: usize = 32;
const MAX_CODESEARCH_FILES: usize = 10_000;

struct CodeSearchQuery<'a> {
    query_lower: String,
    query_tokens: Vec<String>,
    kind_filter: Option<CodeSearchSymbolKind>,
    workspace_root: &'a Path,
}

impl<'a> CodeSearchQuery<'a> {
    fn new(
        workspace_root: &'a Path,
        query: &str,
        kind_filter: Option<CodeSearchSymbolKind>,
    ) -> Self {
        let query_lower = query.to_ascii_lowercase();
        let query_tokens = query_lower
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|t| !t.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        Self {
            query_lower,
            query_tokens,
            kind_filter,
            workspace_root,
        }
    }
}
fn collect_symbol_hits_recursive(
    search: &CodeSearchQuery<'_>,
    current_path: &Path,
    depth: usize,
    files_scanned: &mut usize,
    hits: &mut Vec<CodeSearchHit>,
) {
    if depth > MAX_CODESEARCH_DEPTH || *files_scanned >= MAX_CODESEARCH_FILES {
        return;
    }
    let meta = match fs::symlink_metadata(current_path) {
        Ok(m) => m,
        Err(err) => {
            tracing::debug!(error = %err, path = %current_path.display(), "codesearch metadata failed");
            return;
        }
    };
    if meta.file_type().is_symlink() {
        return;
    }
    if meta.is_file() {
        scan_single_file(search, current_path, files_scanned, hits);
        return;
    }
    let entries = match fs::read_dir(current_path) {
        Ok(e) => e,
        Err(err) => {
            tracing::debug!(error = %err, path = %current_path.display(), "codesearch read_dir failed");
            return;
        }
    };
    for entry_res in entries {
        if *files_scanned >= MAX_CODESEARCH_FILES {
            break;
        }
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, dir = %current_path.display(), "codesearch dir entry error");
                continue;
            }
        };
        let path = entry.path();
        let entry_meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(err) => {
                tracing::debug!(error = %err, path = %path.display(), "codesearch entry metadata failed");
                continue;
            }
        };
        if entry_meta.file_type().is_symlink() {
            continue;
        }
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') || flm_box::IGNORED_WALK_DIRS.contains(&name_str.as_ref()) {
            continue;
        }
        if entry_meta.is_dir() {
            collect_symbol_hits_recursive(
                search,
                &path,
                depth.saturating_add(1),
                files_scanned,
                hits,
            );
        } else if entry_meta.is_file() {
            scan_single_file(search, &path, files_scanned, hits);
        }
    }
}

fn scan_single_file(
    search: &CodeSearchQuery<'_>,
    file_path: &Path,
    files_scanned: &mut usize,
    hits: &mut Vec<CodeSearchHit>,
) {
    if *files_scanned >= MAX_CODESEARCH_FILES || crate::tools::fs::is_secret_file_path(file_path) {
        return;
    }
    let meta = match fs::symlink_metadata(file_path) {
        Ok(m) => m,
        Err(err) => {
            tracing::debug!(error = %err, path = %file_path.display(), "codesearch file metadata failed");
            return;
        }
    };
    if meta.file_type().is_symlink() || meta.len() > MAX_CODESEARCH_FILE_BYTES {
        return;
    }
    let content = match fs::read_to_string(file_path) {
        Ok(c) => c,
        Err(err) => {
            tracing::trace!(error = %err, path = %file_path.display(), "codesearch skipped unreadable/non-UTF-8 file");
            return;
        }
    };
    *files_scanned += 1;
    let rel_path = file_path
        .strip_prefix(search.workspace_root)
        .unwrap_or(file_path)
        .to_string_lossy()
        .replace('\\', "/");

    let lines: Vec<&str> = content.lines().collect();
    let token_refs: Vec<&str> = search.query_tokens.iter().map(String::as_str).collect();

    for (idx, &raw_line) in lines.iter().enumerate() {
        if let Some((sym_kind, sym_name)) = extract_symbol_declaration(raw_line) {
            if let Some(req_kind) = search.kind_filter
                && req_kind != sym_kind
            {
                continue;
            }
            let score = score_symbol_match(&sym_name, raw_line, &search.query_lower, &token_refs);
            if score > 0.0 {
                let start_line = idx + 1;
                let end_idx = (idx + 8).min(lines.len().saturating_sub(1));
                let snippet = match lines.get(idx..=end_idx) {
                    Some(slice) => slice.join("\n"),
                    None => String::new(),
                };
                hits.push(CodeSearchHit {
                    path: rel_path.clone(),
                    line: start_line,
                    end_line: end_idx + 1,
                    symbol_name: sym_name,
                    symbol_kind: sym_kind,
                    signature: raw_line.trim().to_owned(),
                    snippet,
                    score,
                });
            }
        }
    }
}

fn extract_symbol_declaration(line: &str) -> Option<(CodeSearchSymbolKind, String)> {
    let trimmed = line.trim();
    if trimmed.starts_with("//") || trimmed.starts_with('#') || trimmed.starts_with('*') {
        return None;
    }
    let stripped = trimmed
        .trim_start_matches("pub(crate) ")
        .trim_start_matches("pub(super) ")
        .trim_start_matches("pub ")
        .trim_start_matches("export ")
        .trim_start_matches("default ")
        .trim_start_matches("async ")
        .trim_start_matches("const ")
        .trim_start_matches("unsafe ");

    let prefixes: &[(&str, CodeSearchSymbolKind)] = &[
        ("fn ", CodeSearchSymbolKind::Function),
        ("def ", CodeSearchSymbolKind::Function),
        ("func ", CodeSearchSymbolKind::Function),
        ("function ", CodeSearchSymbolKind::Function),
        ("struct ", CodeSearchSymbolKind::StructOrClass),
        ("class ", CodeSearchSymbolKind::StructOrClass),
        ("enum ", CodeSearchSymbolKind::Enum),
        ("trait ", CodeSearchSymbolKind::TraitOrInterface),
        ("interface ", CodeSearchSymbolKind::TraitOrInterface),
        ("mixin ", CodeSearchSymbolKind::TraitOrInterface),
        ("type ", CodeSearchSymbolKind::TypeOrConst),
        ("const ", CodeSearchSymbolKind::TypeOrConst),
        ("mod ", CodeSearchSymbolKind::Module),
    ];

    for &(prefix, kind) in prefixes {
        if let Some(rest) = stripped.strip_prefix(prefix) {
            let ident: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !ident.is_empty() {
                return Some((kind, ident));
            }
        }
    }
    None
}

fn score_symbol_match(
    symbol_name: &str,
    signature_line: &str,
    query_lower: &str,
    query_tokens: &[&str],
) -> f64 {
    let sym_lower = symbol_name.to_ascii_lowercase();
    let sig_lower = signature_line.to_ascii_lowercase();
    if sym_lower == *query_lower {
        return 100.0;
    }
    if sym_lower.starts_with(query_lower) {
        return 85.0;
    }
    if sym_lower.contains(query_lower) {
        return 75.0;
    }
    let matched_tokens = query_tokens
        .iter()
        .filter(|&&tok| sym_lower.contains(tok) || sig_lower.contains(tok))
        .fold(0_u32, |acc, _| acc.saturating_add(1));
    if matched_tokens == 0 {
        return 0.0;
    }
    let total_tokens = query_tokens
        .iter()
        .fold(0_u32, |acc, _| acc.saturating_add(1))
        .max(1);
    (f64::from(matched_tokens) / f64::from(total_tokens)) * 60.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_codesearch_skips_symlinks_secrets_and_oversized_files()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        fs::write(dir.path().join("lib.rs"), "pub fn target_symbol() {}\n")?;
        fs::write(dir.path().join(".env"), "pub fn target_symbol() {}\n")?;
        let oversized = format!("pub fn target_symbol() {{}}\n{}", "a".repeat(1_100_000));
        fs::write(dir.path().join("huge.rs"), oversized)?;
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.path().join("lib.rs"), dir.path().join("linked.rs"))?;

        let sandbox = FsSandbox::new(dir.path())?;
        let tool = CodeSearchTool::new(sandbox);
        let out: CodeSearchResult = serde_json::from_value(
            tool.execute_sync(&serde_json::json!({ "query": "target_symbol" }))?,
        )?;
        assert_eq!(out.files_scanned, 1);
        assert_eq!(out.hits.len(), 1);
        assert_eq!(out.hits[0].path, "lib.rs");
        Ok(())
    }
}
