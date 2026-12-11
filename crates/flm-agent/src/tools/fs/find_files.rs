//! Sandboxed fast file and directory discovery tool (`find_files` / `glob`, `#[llm_tool]`).
//!
//! Enforces file-count (`max_files_scanned`) and wall-clock runtime (`timeout_ms`) budgets,
//! skips heavy build/VCS/vendor directories (`flm_box::IGNORED_WALK_DIRS`), and refuses
//! to follow directory symlinks by default to protect against symlink loops and symlinked monorepos.

#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use super::FsSandbox;
use crate::{
    names::{TOOL_NAME_FIND_FILES, TOOL_NAME_GLOB},
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
    types::ToolName,
};

/// Default maximum number of matching entries returned by `find_files`.
pub const DEFAULT_FIND_MAX_RESULTS: usize = 200;
/// Hard ceiling on returned entries for `find_files`.
pub const MAX_FIND_RESULTS_CEILING: usize = 1_000;
/// Default maximum number of filesystem entries visited in a `find_files` walk.
pub const DEFAULT_FIND_MAX_FILES_SCANNED: usize = 10_000;
/// Default wall-clock runtime budget in milliseconds for a `find_files` walk (15 seconds).
pub const DEFAULT_FIND_TIMEOUT_MS: u64 = 15_000;
/// Hard upper ceiling in milliseconds for a `find_files` walk (60 seconds / 1 minute).
pub const MAX_FIND_TIMEOUT_MS: u64 = 60_000;

/// Node kind filter for [`FindFilesTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FindEntryKind {
    /// Regular file only (`-type f`).
    File,
    /// Directory only (`-type d`).
    Directory,
}

/// Strongly-typed arguments for `find_files` / `glob` (`#[llm_tool]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FindFilesArgs {
    /// Optional glob or substring pattern (e.g. `**/*.rs`, `Cargo.toml`, `*test*`). Defaults to `*`.
    #[serde(default)]
    pub pattern: Option<String>,
    /// Optional relative directory path within the workspace sandbox to start searching from.
    #[serde(default)]
    pub path: Option<String>,
    /// Optional file extension filter without leading dot (e.g. `"rs"`, `"py"`, `"toml"`).
    #[serde(default)]
    pub extension: Option<String>,
    /// Optional entry kind filter (`"file"` or `"directory"`).
    #[serde(default, alias = "type")]
    pub kind: Option<FindEntryKind>,
    /// Optional maximum directory traversal depth (`1` = immediate children only).
    #[serde(default)]
    pub max_depth: Option<usize>,
    /// Whether to include hidden dotfiles and dot-directories. Defaults to `false`.
    #[serde(default)]
    pub include_hidden: bool,
    /// Maximum number of matching entries to return (default `200`, max `1000`).
    #[serde(default)]
    pub max_results: Option<usize>,
    /// Maximum number of entries visited before stopping early (default `10000`).
    #[serde(default)]
    pub max_files_scanned: Option<usize>,
    /// Maximum wall-clock runtime in milliseconds before stopping early (default `15000`, max `60000`).
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

/// Metadata entry for a discovered file or directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoundFileEntry {
    /// Relative path within the workspace sandbox.
    pub path: String,
    /// Entry kind (`"file"` or `"directory"`).
    pub kind: FindEntryKind,
    /// Size in bytes (`0` for directories).
    pub size_bytes: u64,
    /// Last modification timestamp in milliseconds since Unix epoch.
    pub modified_epoch_ms: u64,
}

/// Result returned by `find_files` / `glob`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FindFilesResult {
    /// Pattern used for matching.
    pub pattern: String,
    /// Total number of matching entries returned.
    pub count: usize,
    /// Total number of filesystem entries scanned.
    pub entries_scanned: usize,
    /// Whether results were truncated by `max_results`, `max_files_scanned`, or `timeout_ms`.
    pub truncated: bool,
    /// Diagnostic explanation if `truncated == true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncation_reason: Option<String>,
    /// Discovered matching entries.
    pub entries: Vec<FoundFileEntry>,
}

/// Sandboxed `#[llm_tool]` for fast glob and metadata file discovery (`find_files` / `glob`).
#[derive(Debug, Clone)]
pub struct FindFilesTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl FindFilesTool {
    /// Creates a new `FindFilesTool` (`"find_files"`) bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(&crate::prompts::render_tool_find_files_description())
                .with_idempotent(true);
        Self { spec, sandbox }
    }

    /// Creates a `FindFilesTool` under the wire alias `"glob"`.
    #[must_use]
    pub fn new_glob(sandbox: FsSandbox) -> Self {
        let mut tool = Self::new(sandbox);
        tool.spec = tool.spec.with_name(ToolName::new(TOOL_NAME_GLOB));
        tool.spec.description = crate::prompts::render_tool_glob_description();
        tool
    }

    fn rel_path_of(&self, full_path: &Path) -> String {
        full_path
            .strip_prefix(self.sandbox.root())
            .map_or_else(
                |_strip_err| full_path.to_string_lossy().into_owned(),
                |rel| rel.to_string_lossy().into_owned(),
            )
            .replace('\\', "/")
    }
}

crate::impl_rust_tool_for!(
    FindFilesTool,
    TOOL_NAME_FIND_FILES,
    FindFilesArgs,
    crate::prompts::render_tool_find_files_description()
);

impl Tool for FindFilesTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: FindFilesArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid find_files arguments: {err}"),
            })?;

        let raw_path = parsed.path.as_deref().unwrap_or(".");
        let start_path = self.sandbox.resolve_path(self.name(), raw_path)?;
        if !start_path.exists() {
            return Err(ToolError::NotFound {
                name: self.name().clone(),
                detail: format!("path '{raw_path}' does not exist"),
            });
        }

        let pattern_str = parsed
            .pattern
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("*");
        let clean_ext = parsed
            .extension
            .as_deref()
            .map(|e| e.trim().trim_start_matches('.').to_owned());
        let max_results = parsed
            .max_results
            .unwrap_or(DEFAULT_FIND_MAX_RESULTS)
            .clamp(1, MAX_FIND_RESULTS_CEILING);
        let max_scanned = parsed
            .max_files_scanned
            .unwrap_or(DEFAULT_FIND_MAX_FILES_SCANNED)
            .max(1);
        let timeout_dur = Duration::from_millis(
            parsed
                .timeout_ms
                .unwrap_or(DEFAULT_FIND_TIMEOUT_MS)
                .clamp(1, MAX_FIND_TIMEOUT_MS),
        );
        let started = Instant::now();

        let mut entries = Vec::new();
        let mut entries_scanned = 0usize;
        let mut stop_reason: Option<String> = None;

        let mut queue: VecDeque<(PathBuf, usize)> = VecDeque::new();
        queue.push_back((start_path, 0));

        while let Some((dir_path, depth)) = queue.pop_front() {
            if stop_reason.is_some() {
                break;
            }
            if parsed.max_depth.is_some_and(|max_d| depth >= max_d) {
                continue;
            }
            let Ok(rd) = fs::read_dir(&dir_path) else {
                continue;
            };
            let mut items: Vec<fs::DirEntry> = Vec::new();
            for entry_res in rd {
                match entry_res {
                    Ok(e) => items.push(e),
                    Err(err) => {
                        tracing::debug!(error = %err, dir = %dir_path.display(), "Failed reading directory entry in find_files");
                    }
                }
            }
            items.sort_by_key(fs::DirEntry::file_name);

            for item in items {
                entries_scanned = entries_scanned.saturating_add(1);
                if entries_scanned > max_scanned {
                    stop_reason = Some(format!(
                        "stopped early after scanning {max_scanned} entries; narrow `path` or `pattern`"
                    ));
                    break;
                }
                if started.elapsed() >= timeout_dur {
                    stop_reason = Some(format!(
                        "stopped early after {timeout_dur:?} runtime budget; narrow `path` or `pattern`"
                    ));
                    break;
                }

                let Ok(ft) = item.file_type() else {
                    continue;
                };
                // Never follow symlinks to protect against loops and symlinked monorepo mounts
                if ft.is_symlink() {
                    continue;
                }

                let name = item.file_name().to_string_lossy().into_owned();
                if !parsed.include_hidden && name.starts_with('.') {
                    continue;
                }
                let child_path = item.path();
                if ft.is_dir() && flm_box::IGNORED_WALK_DIRS.contains(&name.as_str()) {
                    continue;
                }

                let entry_kind = if ft.is_dir() {
                    FindEntryKind::Directory
                } else {
                    FindEntryKind::File
                };
                let rel_path = self.rel_path_of(&child_path);

                let kind_ok = parsed.kind.is_none_or(|k| k == entry_kind);
                let ext_ok = clean_ext
                    .as_deref()
                    .is_none_or(|ext| name.ends_with(&format!(".{ext}")));
                let pat_ok = flm_box::applets_fs::glob_matches_public(pattern_str, &name)
                    || flm_box::applets_fs::glob_matches_public(pattern_str, &rel_path)
                    || (!pattern_str.contains('*') && rel_path.contains(pattern_str));

                if kind_ok && ext_ok && pat_ok {
                    if entries.len() < max_results {
                        let (size_bytes, modified_epoch_ms) = match item.metadata() {
                            Ok(m) => {
                                let sz = if m.is_dir() { 0 } else { m.len() };
                                let mtime_ms = match m.modified() {
                                    Ok(t) => match t.duration_since(UNIX_EPOCH) {
                                        Ok(d) => match u64::try_from(d.as_millis()).as_ref() {
                                            Ok(&val) => val,
                                            Err(_overflow) => u64::MAX,
                                        },
                                        Err(pre_epoch) => {
                                            tracing::debug!(error = %pre_epoch, "File mtime is before UNIX_EPOCH in find_files");
                                            0
                                        }
                                    },
                                    Err(err) => {
                                        tracing::debug!(error = %err, "Failed reading file mtime in find_files");
                                        0
                                    }
                                };
                                (sz, mtime_ms)
                            }
                            Err(err) => {
                                tracing::debug!(error = %err, "Failed reading file metadata in find_files");
                                (0, 0)
                            }
                        };
                        entries.push(FoundFileEntry {
                            path: rel_path,
                            kind: entry_kind,
                            size_bytes,
                            modified_epoch_ms,
                        });
                    } else if stop_reason.is_none() {
                        stop_reason = Some(format!(
                            "showing first {max_results} matching entries; narrow `path` or `pattern`"
                        ));
                    }
                }

                if ft.is_dir() {
                    queue.push_back((child_path, depth + 1));
                }
            }
        }

        let res = FindFilesResult {
            pattern: pattern_str.to_owned(),
            count: entries.len(),
            entries_scanned,
            truncated: stop_reason.is_some(),
            truncation_reason: stop_reason,
            entries,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed to serialize find_files result: {err}"),
        })
    }
}
