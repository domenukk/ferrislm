//! Sandboxed file search tool with regex and literal matching across workspace files.

#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    fs,
    io::Read,
    path::{Path, PathBuf},
};

use flm_config::HotReloadConfigEngine;
use regex::RegexBuilder;
use serde::{Deserialize, Serialize};

use super::FsSandbox;
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
    tools::fs::{VirtualConfigKind, is_secret_file_path, parse_virtual_config_path},
    types::ToolName,
};

/// Default maximum number of matching lines returned in a single search operation.
pub const DEFAULT_MAX_SEARCH_RESULTS: usize = 100;

/// Hard upper ceiling on search results to prevent memory exhaustion and message blowout.
pub const MAX_SEARCH_RESULTS_CEILING: usize = 1_000;

/// Maximum file size in bytes to search within (10 MiB). Larger files are skipped.
pub const MAX_SEARCH_FILE_BYTES: u64 = 10 * 1024 * 1024;

/// Maximum line snippet length in characters.
pub const MAX_SNIPPET_CHARS: usize = 500;

/// Number of leading bytes probed when classifying a file as binary.
const BINARY_PROBE_BYTES: usize = 4096;

/// Suffix appended to line snippets cut at [`MAX_SNIPPET_CHARS`].
const SNIPPET_TRUNCATION_MARKER: &str = "...";

/// Virtual directory that exposes the live agent configuration files.
const VIRTUAL_CONFIG_DIR: &str = ".ferrislm";

/// File name and sandbox-relative path of the virtual `agent.toml`.
const VIRTUAL_AGENT_TOML: (&str, &str) = ("agent.toml", ".ferrislm/agent.toml");

/// File name and sandbox-relative path of the virtual `mcp.json`.
const VIRTUAL_MCP_JSON: (&str, &str) = ("mcp.json", ".ferrislm/mcp.json");

const fn default_true() -> bool {
    true
}

/// Default maximum number of files scanned in a single `search_files` walk.
pub const DEFAULT_MAX_SEARCH_FILES_SCANNED: usize = 10_000;
/// Default wall-clock timeout in milliseconds for a single `search_files` walk (15 seconds).
pub const DEFAULT_SEARCH_WALK_TIMEOUT_MS: u64 = 15_000;
/// Hard upper ceiling in milliseconds for a `search_files` walk (60 seconds / 1 minute).
pub const MAX_SEARCH_WALK_TIMEOUT_MS: u64 = 60_000;

/// Output granularity mode for [`SearchFilesTool`] (`rg` compatibility).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SearchOutputMode {
    /// Return matching lines with 1-indexed line numbers and optional context lines (default).
    #[default]
    Content,
    /// Return only the relative paths of matching files (`rg -l`).
    FilesWithMatches,
    /// Return per-file match counts (`rg -c`).
    Count,
}

/// Per-file match count entry when `output_mode == SearchOutputMode::Count`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileMatchCount {
    /// Relative path of the matching file within the sandbox.
    pub path: String,
    /// Number of matching lines in the file.
    pub count: usize,
}

/// Strongly typed arguments for the search files tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SearchFilesArgs {
    /// Regex or literal search query.
    #[serde(alias = "pattern", alias = "regex")]
    pub query: String,
    /// Optional sub-path filter.
    #[serde(
        default,
        alias = "path_filter",
        alias = "dir",
        alias = "directory",
        alias = "file"
    )]
    pub path: Option<String>,
    /// Optional glob/extension filter (e.g. `*.rs`).
    #[serde(default, alias = "extension")]
    pub file_pattern: Option<String>,
    /// Force regex (`true`) or literal (`false`).
    #[serde(default)]
    pub is_regex: Option<bool>,
    /// Case-sensitive match (default `true`).
    #[serde(default = "default_true")]
    pub case_sensitive: bool,
    /// Output mode (`content`, `files_with_matches`, `count`).
    #[serde(default)]
    pub output_mode: Option<SearchOutputMode>,
    /// Symmetric context lines (`-C`).
    #[serde(default)]
    pub context_lines: Option<usize>,
    /// Leading context lines (`-B`).
    #[serde(default)]
    pub before_context: Option<usize>,
    /// Trailing context lines (`-A`).
    #[serde(default)]
    pub after_context: Option<usize>,
    /// Max matches returned (default 100, max 1000).
    #[serde(default)]
    pub max_results: Option<usize>,
    /// Max files scanned (default 10000).
    #[serde(default)]
    pub max_files_scanned: Option<usize>,
    /// Max walk duration in ms (default 15000).
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// Include hidden dot-directories (e.g. `.cache`, `.cargo`) in directory walks (default `false`).
    #[serde(default)]
    pub include_hidden: bool,
}

/// A single line match from a file search.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchMatch {
    /// Relative path of the matching file within the sandbox.
    pub path: String,
    /// 1-indexed line number of the match.
    pub line_number: usize,
    /// Content of the matching line.
    pub line_content: String,
    /// Preceding context lines when `context_lines` or `before_context` is set.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub context_before: Vec<String>,
    /// Following context lines when `context_lines` or `after_context` is set.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub context_after: Vec<String>,
}

/// Strongly typed result for the search files tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchFilesResult {
    /// The search query that was executed.
    pub query: String,
    /// Total number of matches returned.
    pub total_matches: usize,
    /// Total number of files scanned during the walk.
    pub files_scanned: usize,
    /// Whether more matches existed beyond `max_results` or the walk stopped early.
    pub truncated: bool,
    /// Diagnostic reason if the search was truncated due to `max_results`, `max_files_scanned`, or `timeout_ms`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncation_reason: Option<String>,
    /// Matching line occurrences across searched files (`output_mode == "content"`).
    pub matches: Vec<SearchMatch>,
    /// Matching file paths (`output_mode == "files_with_matches"`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files_with_matches: Vec<String>,
    /// Per-file match counts (`output_mode == "count"`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub file_counts: Vec<FileMatchCount>,
}

/// Sandboxed tool for searching file contents using regex or literal text.
#[derive(Debug, Clone)]
pub struct SearchFilesTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl SearchFilesTool {
    /// Creates a new `SearchFilesTool` with the given sandbox.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_search_files_description());

        Self { spec, sandbox }
    }

    /// Creates a new `SearchFilesTool` with the given sandbox under the alias `"grep"`.
    #[must_use]
    pub fn new_grep(sandbox: FsSandbox) -> Self {
        let mut tool = Self::new(sandbox);
        tool.spec = tool
            .spec
            .with_name(ToolName::new(crate::names::TOOL_NAME_GREP));
        tool.spec.description = crate::prompts::render_tool_grep_description();
        tool
    }

    fn matches_pattern(file_name: &str, rel_path: &str, pattern: &str) -> bool {
        let pat = pattern.trim();
        if pat.is_empty() || pat == "*" || pat == "*.*" {
            return true;
        }

        if let Some(suffix) = pat.strip_prefix('*') {
            return file_name.ends_with(suffix) || rel_path.ends_with(suffix);
        }

        if let Some(ext) = pat.strip_prefix('.') {
            return file_name.ends_with(&format!(".{ext}"));
        }

        if !pat.contains('.') && !pat.contains('/') && file_name.ends_with(&format!(".{pat}")) {
            return true;
        }

        file_name == pat || rel_path == pat || rel_path.contains(pat)
    }

    /// Returns `false` only when `file_pattern` is set and `file_name`/`rel_path` do not match it.
    fn passes_file_filter(file_pattern: Option<&str>, file_name: &str, rel_path: &str) -> bool {
        file_pattern.is_none_or(|pattern| Self::matches_pattern(file_name, rel_path, pattern))
    }

    fn is_binary_file(path: &Path) -> bool {
        let mut file = match fs::File::open(path) {
            Ok(f) => f,
            Err(err) => {
                tracing::debug!(error = %err, path = %path.display(), "Failed opening file for binary probe in search_files");
                return true;
            }
        };

        let mut probe = [0u8; BINARY_PROBE_BYTES];
        let bytes_read = match file.read(&mut probe) {
            Ok(n) => n,
            Err(err) => {
                tracing::debug!(error = %err, path = %path.display(), "Failed reading binary probe bytes in search_files");
                return true;
            }
        };

        probe
            .get(..bytes_read)
            .is_none_or(|prefix| prefix.contains(&0))
    }

    fn should_search_file(file_path: &Path) -> bool {
        if is_secret_file_path(file_path) {
            tracing::debug!(path = %file_path.display(), "search_files skipped secret file");
            return false;
        }
        let meta = match fs::metadata(file_path) {
            Ok(m) => m,
            Err(err) => {
                tracing::debug!(error = %err, path = %file_path.display(), "Failed reading file metadata in search_files");
                return false;
            }
        };
        meta.len() <= MAX_SEARCH_FILE_BYTES && !Self::is_binary_file(file_path)
    }

    fn build_query_matcher(
        &self,
        parsed_args: &SearchFilesArgs,
    ) -> Result<QueryMatcher, ToolError> {
        let build_regex = || {
            RegexBuilder::new(&parsed_args.query)
                .case_insensitive(!parsed_args.case_sensitive)
                .build()
        };
        let literal = || {
            if parsed_args.case_sensitive {
                QueryMatcher::LiteralCaseSensitive(parsed_args.query.clone())
            } else {
                QueryMatcher::LiteralCaseInsensitive(parsed_args.query.to_lowercase())
            }
        };
        match parsed_args.is_regex {
            Some(true) => {
                build_regex()
                    .map(QueryMatcher::Regex)
                    .map_err(|err| ToolError::InvalidArgs {
                        name: self.name().clone(),
                        reason: format!(
                            "invalid regular expression '{}': {err}",
                            parsed_args.query
                        ),
                    })
            }
            Some(false) => Ok(literal()),
            None => Ok(build_regex().map_or_else(
                |err| {
                    tracing::debug!(error = %err, query = %parsed_args.query, "Query is not a valid regex; falling back to literal match");
                    literal()
                },
                QueryMatcher::Regex,
            )),
        }
    }

    fn ensure_agent_edit_enabled(
        &self,
        engine: &HotReloadConfigEngine,
        target: &str,
    ) -> Result<(), ToolError> {
        if engine.is_agent_edit_enabled() {
            return Ok(());
        }
        Err(ToolError::PermissionDenied {
            name: self.name().clone(),
            permission: Permission::ReadLocal,
            reason: format!(
                "access to {target} is disabled ([tools].allow_agent_config_edit = false)"
            ),
        })
    }

    /// Searches the two virtual config files, honouring `file_pattern`.
    fn search_virtual_files(
        engine: &HotReloadConfigEngine,
        file_pattern: Option<&str>,
        query_matcher: &QueryMatcher,
        acc: &mut MatchAccumulator,
    ) {
        let virtual_files = [
            (VIRTUAL_AGENT_TOML, engine.active_toml()),
            (VIRTUAL_MCP_JSON, engine.active_mcp_json()),
        ];
        for ((fname, rel), content) in virtual_files {
            if acc.stop_if_max_results_reached() {
                break;
            }
            if !Self::passes_file_filter(file_pattern, fname, rel) {
                continue;
            }
            acc.search_text(&content, rel, query_matcher);
        }
    }

    fn rel_path_of(&self, path: &Path, fallback: &str) -> String {
        const WINDOWS_PATH_SEP: char = '\\';
        const POSIX_PATH_SEP: &str = "/";
        match path.strip_prefix(self.sandbox.root()) {
            Ok(p) => p
                .to_string_lossy()
                .replace(WINDOWS_PATH_SEP, POSIX_PATH_SEP),
            Err(err) => {
                tracing::trace!(error = %err, path = %path.display(), "strip_prefix failed in search_files::rel_path_of; using fallback");
                fallback.replace(WINDOWS_PATH_SEP, POSIX_PATH_SEP)
            }
        }
    }

    /// Breadth-first walk of `root`, searching every regular, non-binary, size-capped file
    /// while enforcing `max_files_scanned`, `timeout_ms`, symlink skipping, and `IGNORED_WALK_DIRS`.
    fn search_directory(
        &self,
        root: &Path,
        raw_path: &str,
        file_pattern: Option<&str>,
        include_hidden: bool,
        query_matcher: &QueryMatcher,
        acc: &mut MatchAccumulator,
    ) {
        let mut queue = VecDeque::new();
        queue.push_back(root.to_path_buf());

        while let Some(current_dir) = queue.pop_front() {
            if acc.is_walk_exhausted() || acc.stop_if_max_results_reached() {
                break;
            }
            let read_dir = match fs::read_dir(&current_dir) {
                Ok(rd) => rd,
                Err(err) => {
                    tracing::debug!(dir = %current_dir.display(), error = %err, "skipping unreadable directory");
                    continue;
                }
            };

            let mut dir_entries: Vec<PathBuf> = Vec::new();
            for entry_res in read_dir {
                let entry = match entry_res {
                    Ok(e) => e,
                    Err(err) => {
                        tracing::debug!(error = %err, dir = %current_dir.display(), "Failed reading directory entry in search_files");
                        continue;
                    }
                };
                let entry_path = entry.path();
                let file_type = match entry.file_type() {
                    Ok(ft) => ft,
                    Err(err) => {
                        tracing::debug!(error = %err, path = %entry_path.display(), "Failed reading entry file_type in search_files");
                        continue;
                    }
                };

                // Never traverse symlinks (prevents infinite loops and symlinked monorepos/subrepos)
                if file_type.is_symlink() {
                    continue;
                }

                let file_name = entry.file_name().to_string_lossy().into_owned();
                if file_type.is_dir() {
                    if !include_hidden
                        && file_name.starts_with('.')
                        && raw_path != file_name
                        && !raw_path.starts_with(&format!("{file_name}/"))
                    {
                        continue;
                    }
                    if flm_box::IGNORED_WALK_DIRS.contains(&file_name.as_str())
                        && raw_path != file_name
                    {
                        continue;
                    }
                    queue.push_back(entry_path);
                } else if file_type.is_file() {
                    dir_entries.push(entry_path);
                }
            }

            dir_entries.sort();

            for file_path in dir_entries {
                if acc.stop_if_max_results_reached() || !acc.tick_file_scanned() {
                    break;
                }
                let rel_path = self.rel_path_of(&file_path, &file_path.to_string_lossy());
                let file_name = file_path
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned());

                if !Self::passes_file_filter(file_pattern, &file_name, &rel_path) {
                    continue;
                }
                if !Self::should_search_file(&file_path) {
                    continue;
                }

                acc.search_file(&file_path, &rel_path, query_matcher);
            }
        }
    }

    fn serialize_result(&self, res: SearchFilesResult) -> Result<serde_json::Value, ToolError> {
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing search_files result: {err}"),
        })
    }
}

/// Bounded collector for matching lines: counts every hit, stores at most `max_results`,
/// and enforces file-count and wall-clock runtime limits.
struct MatchAccumulator {
    matches: Vec<SearchMatch>,
    files_with_matches: Vec<String>,
    file_counts: Vec<FileMatchCount>,
    total_matches: usize,
    max_results: usize,
    output_mode: SearchOutputMode,
    before_context: usize,
    after_context: usize,
    files_scanned: usize,
    max_files_scanned: usize,
    started_at: flm_common::Instant,
    timeout_duration: std::time::Duration,
    stop_reason: Option<String>,
}

impl MatchAccumulator {
    fn new(
        max_results: usize,
        output_mode: SearchOutputMode,
        before_context: usize,
        after_context: usize,
        max_files_scanned: usize,
        timeout_ms: u64,
    ) -> Self {
        Self {
            matches: Vec::new(),
            files_with_matches: Vec::new(),
            file_counts: Vec::new(),
            total_matches: 0,
            max_results,
            output_mode,
            before_context,
            after_context,
            files_scanned: 0,
            max_files_scanned,
            started_at: flm_common::Instant::now(),
            timeout_duration: std::time::Duration::from_millis(timeout_ms),
            stop_reason: None,
        }
    }

    const fn is_walk_exhausted(&self) -> bool {
        self.stop_reason.is_some()
    }

    const fn has_reached_max_results(&self) -> bool {
        match self.output_mode {
            SearchOutputMode::Content => self.matches.len() >= self.max_results,
            SearchOutputMode::FilesWithMatches => self.files_with_matches.len() >= self.max_results,
            SearchOutputMode::Count => self.file_counts.len() >= self.max_results,
        }
    }

    fn stop_if_max_results_reached(&mut self) -> bool {
        if self.has_reached_max_results() {
            if self.stop_reason.is_none() {
                self.stop_reason = Some(format!(
                    "stopped early after reaching max_results ({}); narrow `path` or `file_pattern`",
                    self.max_results
                ));
            }
            true
        } else {
            false
        }
    }

    fn tick_file_scanned(&mut self) -> bool {
        if self.stop_reason.is_some() {
            return false;
        }
        self.files_scanned = self.files_scanned.saturating_add(1);
        if self.files_scanned > self.max_files_scanned {
            self.stop_reason = Some(format!(
                "stopped early after scanning {} files (max_files_scanned reached); narrow `path` or `file_pattern`",
                self.max_files_scanned
            ));
            return false;
        }
        if self.started_at.elapsed() >= self.timeout_duration {
            self.stop_reason = Some(format!(
                "stopped early after {:?} runtime budget; narrow `path` or `file_pattern`",
                self.timeout_duration
            ));
            return false;
        }
        true
    }

    fn sanitize_snippet(line: &str) -> String {
        let raw_line = if line.chars().count() > MAX_SNIPPET_CHARS {
            let mut snippet: String = line.chars().take(MAX_SNIPPET_CHARS).collect();
            snippet.push_str(SNIPPET_TRUNCATION_MARKER);
            snippet
        } else {
            line.to_owned()
        };
        crate::hardening::neutralize_chatml_delimiters(&raw_line)
    }

    fn record_with_context(
        &mut self,
        rel_path: &str,
        line_number: usize,
        line: &str,
        context_before: Vec<String>,
        context_after: Vec<String>,
    ) {
        self.total_matches += 1;
        if self.output_mode != SearchOutputMode::Content || self.matches.len() >= self.max_results {
            return;
        }
        let safe_path = crate::hardening::neutralize_chatml_delimiters(rel_path)
            .replace('\n', "\\n")
            .replace('\r', "\\r")
            .replace('\0', "\\0");
        let line_content = Self::sanitize_snippet(line);

        self.matches.push(SearchMatch {
            path: safe_path,
            line_number,
            line_content,
            context_before,
            context_after,
        });
    }

    fn search_text(&mut self, content: &str, rel_path: &str, query_matcher: &QueryMatcher) {
        let lines: Vec<&str> = content.lines().collect();
        let mut file_hit_count = 0usize;

        for (idx, &line) in lines.iter().enumerate() {
            if query_matcher.is_match(line) {
                file_hit_count += 1;
                let collect_context = self.output_mode == SearchOutputMode::Content
                    && self.matches.len() < self.max_results;
                let before = if collect_context && self.before_context > 0 {
                    let start = idx.saturating_sub(self.before_context);
                    lines
                        .get(start..idx)
                        .unwrap_or(&[])
                        .iter()
                        .map(|l| Self::sanitize_snippet(l))
                        .collect()
                } else {
                    Vec::new()
                };
                let after = if collect_context && self.after_context > 0 {
                    let end = (idx + 1 + self.after_context).min(lines.len());
                    lines
                        .get(idx + 1..end)
                        .unwrap_or(&[])
                        .iter()
                        .map(|l| Self::sanitize_snippet(l))
                        .collect()
                } else {
                    Vec::new()
                };
                self.record_with_context(rel_path, idx + 1, line, before, after);
            }
        }

        if file_hit_count > 0 {
            let safe_path = crate::hardening::neutralize_chatml_delimiters(rel_path);
            if self.files_with_matches.len() < self.max_results {
                self.files_with_matches.push(safe_path.clone());
            }
            if self.file_counts.len() < self.max_results {
                self.file_counts.push(FileMatchCount {
                    path: safe_path,
                    count: file_hit_count,
                });
            }
        }
    }

    fn search_file(&mut self, file_path: &Path, rel_path: &str, query_matcher: &QueryMatcher) {
        let file = match fs::File::open(file_path) {
            Ok(f) => f,
            Err(err) => {
                tracing::debug!(path = %file_path.display(), error = %err, "skipping unreadable file");
                return;
            }
        };
        let mut raw_bytes = Vec::new();
        let mut limited = file.take(MAX_SEARCH_FILE_BYTES.saturating_add(1));
        if let Err(err) = limited.read_to_end(&mut raw_bytes) {
            tracing::debug!(path = %file_path.display(), error = %err, "skipping unreadable file");
            return;
        }
        let exceeded_cap = match u64::try_from(raw_bytes.len()) {
            Ok(len_u64) => len_u64 > MAX_SEARCH_FILE_BYTES,
            Err(err) => {
                tracing::warn!(error = %err, path = %file_path.display(), "search file byte count exceeded u64::MAX");
                true
            }
        };
        if exceeded_cap {
            tracing::debug!(path = %file_path.display(), "skipping oversized file during bounded read");
            return;
        }
        let content = match String::from_utf8(raw_bytes) {
            Ok(s) => s,
            Err(err) => {
                tracing::trace!(path = %file_path.display(), error = %err, "skipping non-UTF-8 file in search_files");
                return;
            }
        };
        self.search_text(&content, rel_path, query_matcher);
    }

    fn into_result(self, query: String) -> SearchFilesResult {
        let over_limit = self.total_matches > self.max_results;
        let truncated = over_limit || self.stop_reason.is_some();
        let truncation_reason = if let Some(reason) = self.stop_reason {
            Some(reason)
        } else if over_limit {
            Some(format!(
                "showing first {} of {} matches; narrow `path` or `file_pattern` or use output_mode=\"files_with_matches\"",
                self.max_results, self.total_matches
            ))
        } else {
            None
        };
        SearchFilesResult {
            query,
            total_matches: self.total_matches,
            files_scanned: self.files_scanned,
            truncated,
            truncation_reason,
            matches: self.matches,
            files_with_matches: self.files_with_matches,
            file_counts: self.file_counts,
        }
    }
}

enum QueryMatcher {
    Regex(regex::Regex),
    LiteralCaseSensitive(String),
    LiteralCaseInsensitive(String),
}

impl QueryMatcher {
    fn is_match(&self, text: &str) -> bool {
        match self {
            Self::Regex(re) => re.is_match(text),
            Self::LiteralCaseSensitive(query) => text.contains(query.as_str()),
            Self::LiteralCaseInsensitive(lower_query) => {
                text.to_lowercase().contains(lower_query.as_str())
            }
        }
    }
}

crate::impl_rust_tool_for!(
    SearchFilesTool,
    SearchFilesArgs,
    crate::names::TOOL_NAME_SEARCH_FILES,
    "Search file contents using regex or literal text within the sandbox root.",
    crate::prompts::render_tool_search_files_description
);

impl Tool for SearchFilesTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn replayed_provenance(
        &self,
        result: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        if let Some(matches) = result.get("matches").and_then(serde_json::Value::as_array) {
            for m in matches {
                if let Some(p) = m.get("path").and_then(serde_json::Value::as_str)
                    && self.sandbox.ledger().is_path_network_tainted(p)
                {
                    return Some(crate::provenance::Provenance::Network {
                        url: format!("workspace://tainted_file/{p}"),
                    });
                }
            }
        }
        if let Some(files) = result
            .get("files_with_matches")
            .and_then(serde_json::Value::as_array)
        {
            for f in files {
                if let Some(p) = f.as_str()
                    && self.sandbox.ledger().is_path_network_tainted(p)
                {
                    return Some(crate::provenance::Provenance::Network {
                        url: format!("workspace://tainted_file/{p}"),
                    });
                }
            }
        }
        None
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args =
            SearchFilesArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid search_files arguments: {err}"),
            })?;

        if parsed_args.query.is_empty() {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "search query cannot be empty".to_owned(),
            });
        }

        let max_results = parsed_args
            .max_results
            .unwrap_or(DEFAULT_MAX_SEARCH_RESULTS)
            .clamp(1, MAX_SEARCH_RESULTS_CEILING);
        let output_mode = parsed_args.output_mode.unwrap_or(SearchOutputMode::Content);
        let before_ctx = parsed_args
            .before_context
            .or(parsed_args.context_lines)
            .map_or(0, |v| v.min(20));
        let after_ctx = parsed_args
            .after_context
            .or(parsed_args.context_lines)
            .map_or(0, |v| v.min(20));
        let max_files_scanned = parsed_args
            .max_files_scanned
            .unwrap_or(DEFAULT_MAX_SEARCH_FILES_SCANNED)
            .max(1);
        let timeout_ms = parsed_args
            .timeout_ms
            .unwrap_or(DEFAULT_SEARCH_WALK_TIMEOUT_MS)
            .clamp(1, MAX_SEARCH_WALK_TIMEOUT_MS);

        let query_matcher = self.build_query_matcher(&parsed_args)?;
        let file_pattern = parsed_args.file_pattern.as_deref();
        let mut acc = MatchAccumulator::new(
            max_results,
            output_mode,
            before_ctx,
            after_ctx,
            max_files_scanned,
            timeout_ms,
        );

        let raw_path = parsed_args.path.as_deref().unwrap_or(".");
        let normalized_dir = raw_path.trim_start_matches("./").trim_end_matches('/');

        if let Some(kind) = parse_virtual_config_path(raw_path)
            && let Some(engine) = self.sandbox.hot_reload_engine()
        {
            self.ensure_agent_edit_enabled(engine, &format!("virtual config '{raw_path}'"))?;
            let content = match kind {
                VirtualConfigKind::AgentToml => engine.active_toml(),
                VirtualConfigKind::McpJson => engine.active_mcp_json(),
            };
            acc.search_text(&content, raw_path, &query_matcher);
            return self.serialize_result(acc.into_result(parsed_args.query));
        }

        if normalized_dir == VIRTUAL_CONFIG_DIR
            && let Some(engine) = self.sandbox.hot_reload_engine()
        {
            self.ensure_agent_edit_enabled(
                engine,
                &format!("virtual directory '{VIRTUAL_CONFIG_DIR}'"),
            )?;
            Self::search_virtual_files(engine, file_pattern, &query_matcher, &mut acc);
            return self.serialize_result(acc.into_result(parsed_args.query));
        }

        let resolved_path = self.sandbox.resolve_path(self.name(), raw_path)?;

        if !resolved_path.exists() {
            return Err(ToolError::NotFound {
                name: self.name().clone(),
                detail: format!("search path '{raw_path}' does not exist"),
            });
        }

        if resolved_path.is_file() {
            if Self::should_search_file(&resolved_path) && acc.tick_file_scanned() {
                let rel_path = self.rel_path_of(&resolved_path, raw_path);
                acc.search_file(&resolved_path, &rel_path, &query_matcher);
            }
        } else if resolved_path.is_dir() {
            self.search_directory(
                &resolved_path,
                raw_path,
                file_pattern,
                parsed_args.include_hidden,
                &query_matcher,
                &mut acc,
            );
        }

        if (normalized_dir.is_empty() || normalized_dir == ".")
            && let Some(engine) = self.sandbox.hot_reload_engine()
            && engine.is_agent_edit_enabled()
            && (!parsed_args.include_hidden || !resolved_path.join(VIRTUAL_CONFIG_DIR).exists())
        {
            Self::search_virtual_files(engine, file_pattern, &query_matcher, &mut acc);
        }

        self.serialize_result(acc.into_result(parsed_args.query))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_search_directory_skips_hidden_dot_dirs_by_default()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        fs::create_dir_all(dir.path().join(".cache"))?;
        fs::write(dir.path().join(".cache/cached.txt"), "needle_token\n")?;
        fs::write(dir.path().join("visible.txt"), "needle_token\n")?;

        let sandbox = FsSandbox::new(dir.path())?;
        let tool = SearchFilesTool::new(sandbox);
        let default_res: SearchFilesResult = serde_json::from_value(
            tool.execute_sync(&serde_json::json!({ "query": "needle_token" }))?,
        )?;
        assert_eq!(default_res.total_matches, 1);
        assert_eq!(default_res.matches[0].path, "visible.txt");

        let hidden_res: SearchFilesResult = serde_json::from_value(tool.execute_sync(
            &serde_json::json!({ "query": "needle_token", "include_hidden": true }),
        )?)?;
        assert_eq!(hidden_res.total_matches, 2);
        Ok(())
    }

    #[test]
    fn test_search_early_stop_single_file_guards_and_case_insensitive_literal()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        for idx in 0..10_usize {
            fs::write(
                dir.path().join(format!("file_{idx:02}.txt")),
                format!("alpha\nNeedle_{idx}\nomega\n"),
            )?;
        }
        fs::write(dir.path().join("secrets.toml"), "API_KEY=Needle_secret\n")?;
        fs::write(dir.path().join("bin.dat"), b"Needle_bin\0binary_payload")?;
        let huge = fs::File::create(dir.path().join("huge.txt"))?;
        huge.set_len(MAX_SEARCH_FILE_BYTES + 1)?;

        let sandbox = FsSandbox::new(dir.path())?;
        let tool = SearchFilesTool::new(sandbox);

        // 1. Early stop in Content mode stops walking files once max_results is reached.
        let content_res: SearchFilesResult =
            serde_json::from_value(tool.execute_sync(&serde_json::json!({
                "query": "needle",
                "is_regex": false,
                "case_sensitive": false,
                "max_results": 2,
                "context_lines": 1,
            }))?)?;
        assert_eq!(content_res.matches.len(), 2);
        assert!(content_res.truncated);
        assert!(content_res.truncation_reason.is_some());
        assert!(
            content_res.files_scanned < 10,
            "expected early walk stop before scanning all 10 files, scanned {}",
            content_res.files_scanned
        );

        // 2. Early stop in FilesWithMatches mode.
        let files_res: SearchFilesResult =
            serde_json::from_value(tool.execute_sync(&serde_json::json!({
                "query": "Needle",
                "output_mode": "files_with_matches",
                "max_results": 2,
            }))?)?;
        assert_eq!(files_res.files_with_matches.len(), 2);
        assert!(files_res.truncated);
        assert!(files_res.files_scanned < 10);

        // 3. Single-file branch enforces secret denial, binary, and MAX_SEARCH_FILE_BYTES guards.
        let secret_err = tool
            .execute_sync(&serde_json::json!({
                "query": "Needle",
                "path": "secrets.toml",
            }))
            .expect_err("single-file guard must deny secrets.toml");
        assert!(matches!(secret_err, ToolError::PermissionDenied { .. }));
        for guarded in ["bin.dat", "huge.txt"] {
            let res: SearchFilesResult =
                serde_json::from_value(tool.execute_sync(&serde_json::json!({
                    "query": "Needle",
                    "path": guarded,
                }))?)?;
            assert_eq!(
                res.total_matches, 0,
                "single-file guard must skip {guarded}"
            );
        }
        Ok(())
    }
}
