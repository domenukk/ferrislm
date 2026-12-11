//! Configurable hierarchical `.gitignore`, `.jjignore`, and `.git/info/exclude` matcher and
//! deterministic FNV-1a workspace tree fingerprinting.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::bloat_guard::{BloatGuard, glob_match};

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0100_0000_01b3;
const FNV1A_FIELD_SEPARATOR: u8 = 0xff;

/// Default VCS metadata directory names automatically excluded at any depth.
pub const DEFAULT_VCS_METADATA_DIRS: &[&str] = &[".git", ".jj"];

/// Default directory-scoped ignore filenames loaded at each directory level.
pub const DEFAULT_SCOPED_IGNORE_FILENAMES: &[&str] = &[".gitignore", ".jjignore"];

/// Default workspace-root-only exclude file paths.
pub const DEFAULT_ROOT_EXCLUDE_PATHS: &[&str] = &[".git/info/exclude"];

/// Single parsed ignore rule scoped to a directory prefix (`""` for workspace root).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IgnoreRule {
    /// Directory scope where the ignore file resides (`""` for root).
    pub scope_dir: String,
    /// Normalized glob pattern relative to `scope_dir`.
    pub pattern: String,
    /// Whether this rule starts with `!` (re-including a previously ignored path).
    pub is_negated: bool,
    /// Whether this rule ends with `/` (matching directories and their descendants only).
    pub dir_only: bool,
    /// Whether the pattern is anchored to `scope_dir` (contains `/` or started with `/`).
    pub is_anchored: bool,
}

/// Configurable hierarchical ignore matcher.
///
/// By default, excludes [`DEFAULT_VCS_METADATA_DIRS`] (`.git` and `.jj`) and supports chaining
/// rules from [`DEFAULT_ROOT_EXCLUDE_PATHS`] and [`DEFAULT_SCOPED_IGNORE_FILENAMES`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IgnoreMatcher {
    rules: Vec<IgnoreRule>,
    metadata_dirs: Vec<String>,
    scoped_ignore_filenames: Vec<String>,
    root_exclude_paths: Vec<String>,
}

impl Default for IgnoreMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl IgnoreMatcher {
    /// Creates an [`IgnoreMatcher`] initialized with [`DEFAULT_VCS_METADATA_DIRS`],
    /// [`DEFAULT_SCOPED_IGNORE_FILENAMES`], and [`DEFAULT_ROOT_EXCLUDE_PATHS`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            rules: Vec::new(),
            metadata_dirs: DEFAULT_VCS_METADATA_DIRS
                .iter()
                .map(|&s| s.to_owned())
                .collect(),
            scoped_ignore_filenames: DEFAULT_SCOPED_IGNORE_FILENAMES
                .iter()
                .map(|&s| s.to_owned())
                .collect(),
            root_exclude_paths: DEFAULT_ROOT_EXCLUDE_PATHS
                .iter()
                .map(|&s| s.to_owned())
                .collect(),
        }
    }

    /// Overrides the VCS metadata directory names excluded at any depth.
    #[must_use]
    pub fn with_metadata_dirs(mut self, dirs: Vec<String>) -> Self {
        self.metadata_dirs = dirs;
        self
    }

    /// Overrides the directory-scoped ignore filenames (e.g. `[".gitignore", ".jjignore"]`).
    #[must_use]
    pub fn with_scoped_ignore_filenames(mut self, filenames: Vec<String>) -> Self {
        self.scoped_ignore_filenames = filenames;
        self
    }

    /// Overrides the root-only exclude file paths (e.g. `[".git/info/exclude"]`).
    #[must_use]
    pub fn with_root_exclude_paths(mut self, paths: Vec<String>) -> Self {
        self.root_exclude_paths = paths;
        self
    }

    /// Returns the configured VCS metadata directory names.
    #[must_use]
    pub fn metadata_dirs(&self) -> &[String] {
        &self.metadata_dirs
    }

    /// Returns the configured directory-scoped ignore filenames.
    #[must_use]
    pub fn scoped_ignore_filenames(&self) -> &[String] {
        &self.scoped_ignore_filenames
    }

    /// Returns the configured root exclude paths.
    #[must_use]
    pub fn root_exclude_paths(&self) -> &[String] {
        &self.root_exclude_paths
    }

    /// Parses and appends ignore lines from `content` scoped to `scope_dir` (`""` for root).
    #[must_use]
    pub fn with_ignore_content(mut self, scope_dir: &str, content: &str) -> Self {
        self.add_ignore_content(scope_dir, content);
        self
    }

    /// Mutably appends ignore rules parsed from `content` under `scope_dir`.
    pub fn add_ignore_content(&mut self, scope_dir: &str, content: &str) {
        let clean_scope = scope_dir.trim_matches('/').to_owned();
        for raw_line in content.lines() {
            if let Some(rule) = parse_ignore_line(&clean_scope, raw_line) {
                self.rules.push(rule);
            }
        }
    }

    /// Returns a cloned [`IgnoreMatcher`] extended with rules from a subdirectory ignore file.
    #[must_use]
    pub fn chain_subdir_ignore(&self, scope_dir: &str, content: &str) -> Self {
        let mut next = self.clone();
        next.add_ignore_content(scope_dir, content);
        next
    }

    /// Builds an [`IgnoreMatcher`] and [`BloatGuard`] from a VFS file map (`full_path -> bytes`)
    /// rooted at `root_prefix` (`"/"` or `"/workspace/"`).
    #[must_use]
    pub fn from_vfs_file_map(
        all_files: &BTreeMap<String, Vec<u8>>,
        root_prefix: &str,
        base_guard: &BloatGuard,
    ) -> (Self, BloatGuard) {
        let mut matcher = Self::new();
        let mut guard = base_guard.clone();
        let mut scoped_ignores: BTreeSet<(usize, String, String)> = BTreeSet::new();

        for (full_path, bytes) in all_files {
            let rel = if root_prefix == "/" {
                full_path.strip_prefix('/').unwrap_or(full_path.as_str())
            } else {
                let Some(stripped) = full_path.strip_prefix(root_prefix) else {
                    continue;
                };
                stripped
            };
            if matcher.root_exclude_paths.iter().any(|p| p == rel) {
                let text = String::from_utf8_lossy(bytes);
                matcher.add_ignore_content("", &text);
                continue;
            }
            if rel == guard.allowlist_filename {
                let text = String::from_utf8_lossy(bytes);
                guard = guard.with_allowlist_content(&text);
                continue;
            }
            let (scope_dir, filename) = rel.rsplit_once('/').unwrap_or(("", rel));
            if matcher
                .scoped_ignore_filenames
                .iter()
                .any(|f| f == filename)
                && !matcher.is_metadata_component(scope_dir)
            {
                let depth = if scope_dir.is_empty() {
                    0
                } else {
                    scope_dir.matches('/').count() + 1
                };
                let text = String::from_utf8_lossy(bytes).into_owned();
                scoped_ignores.insert((depth, scope_dir.to_owned(), text));
            }
        }

        for (_depth, scope_dir, content) in scoped_ignores {
            matcher.add_ignore_content(&scope_dir, &content);
        }
        (matcher, guard)
    }

    /// Returns `true` if `rel_path` (workspace-relative) is ignored.
    #[must_use]
    pub fn is_ignored(&self, rel_path: &str, is_dir: bool) -> bool {
        let clean = rel_path.trim_matches('/');
        if clean.is_empty() {
            return false;
        }
        if self.is_metadata_component(clean) {
            return true;
        }
        let mut prefix = String::new();
        for segment in clean.split('/').take(clean.matches('/').count()) {
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(segment);
            if self.evaluate_single_path(&prefix, true) {
                return true;
            }
        }
        self.evaluate_single_path(clean, is_dir)
    }

    fn is_metadata_component(&self, clean_path: &str) -> bool {
        clean_path
            .split('/')
            .any(|seg| self.metadata_dirs.iter().any(|m| m == seg))
    }

    fn evaluate_single_path(&self, clean_path: &str, is_dir: bool) -> bool {
        let mut ignored = false;
        for rule in &self.rules {
            if rule.dir_only && !is_dir {
                continue;
            }
            if rule_matches_path(rule, clean_path) {
                ignored = !rule.is_negated;
            }
        }
        ignored
    }
}

fn parse_ignore_line(scope_dir: &str, raw_line: &str) -> Option<IgnoreRule> {
    let trimmed = raw_line.trim_end_matches('\r').trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let (is_negated, after_bang) = if let Some(rest) = trimmed.strip_prefix("\\#") {
        (false, format!("#{rest}"))
    } else if let Some(rest) = trimmed.strip_prefix("\\!") {
        (false, format!("!{rest}"))
    } else if let Some(rest) = trimmed.strip_prefix('!') {
        (true, rest.trim().to_owned())
    } else {
        (false, trimmed.to_owned())
    };
    let dir_only = after_bang.ends_with('/');
    let stripped_slash = after_bang.trim_end_matches('/');
    let leading_anchored = stripped_slash.starts_with('/');
    let clean_pat = stripped_slash.trim_start_matches('/').to_owned();
    if clean_pat.is_empty() {
        return None;
    }
    let is_anchored = leading_anchored || clean_pat.contains('/');
    Some(IgnoreRule {
        scope_dir: scope_dir.to_owned(),
        pattern: clean_pat,
        is_negated,
        dir_only,
        is_anchored,
    })
}

fn rule_matches_path(rule: &IgnoreRule, clean_path: &str) -> bool {
    let scoped_rel = if rule.scope_dir.is_empty() {
        clean_path
    } else if let Some(rest) = clean_path
        .strip_prefix(&rule.scope_dir)
        .and_then(|s| s.strip_prefix('/'))
    {
        rest
    } else {
        return false;
    };

    if rule.is_anchored {
        if glob_match(&rule.pattern, scoped_rel) {
            return true;
        }
        if let Some(suffix_pat) = rule.pattern.strip_prefix("**/")
            && (glob_match(suffix_pat, scoped_rel)
                || scoped_rel.match_indices('/').any(|(idx, _)| {
                    scoped_rel
                        .get(idx + 1..)
                        .is_some_and(|sub| glob_match(suffix_pat, sub))
                }))
        {
            return true;
        }
        return false;
    }

    let basename = scoped_rel
        .rsplit_once('/')
        .map_or(scoped_rel, |(_, base)| base);
    glob_match(&rule.pattern, basename) || glob_match(&rule.pattern, scoped_rel)
}

/// Entry describing a single workspace file for fast `(path, size, mtime)` tree fingerprinting.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WorkspaceFingerprintEntry {
    /// Workspace-relative normalized path (`"src/lib.rs"`).
    pub rel_path: String,
    /// File byte size.
    pub size_bytes: u64,
    /// File modification timestamp in nanoseconds since UNIX epoch (`0` when virtual/unavailable).
    pub mtime_nanos: i128,
}

/// Computes a deterministic 16-char hex 64-bit FNV-1a fingerprint over sorted `(rel_path, size, mtime)` entries.
#[must_use]
pub fn compute_tree_fingerprint_fnv1a(entries: &[WorkspaceFingerprintEntry]) -> String {
    let mut sorted = entries.to_vec();
    sorted.sort();
    let mut hash = FNV1A_64_OFFSET_BASIS;
    for item in &sorted {
        hash = fnv1a_update(hash, item.rel_path.as_bytes());
        hash = fnv1a_update(hash, &[FNV1A_FIELD_SEPARATOR]);
        hash = fnv1a_update(hash, &item.size_bytes.to_le_bytes());
        hash = fnv1a_update(hash, &item.mtime_nanos.to_le_bytes());
    }
    hex::encode(hash.to_be_bytes())
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}
