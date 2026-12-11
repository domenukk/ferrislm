//! Sandboxed file editing tool with uniqueness validation and atomic replacement.

#![forbid(unsafe_code)]

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use fast_rands::Rand;
use flm_config::compute_unified_diff;
use serde::{Deserialize, Serialize};

use super::{
    ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED, FsSandbox, MAX_EDITABLE_FILE_BYTES, count_diff_stats,
    is_ferrislm_path,
};
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
    tools::visualization::{FileDiffPayload, ToolVisualizationPayload},
};

/// Strongly typed arguments for the file edit tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EditFileArgs {
    /// Target workspace file path.
    #[serde(alias = "file", alias = "filename", alias = "filepath")]
    pub path: String,
    /// Substring to replace.
    #[serde(
        alias = "target_content",
        alias = "old_string",
        alias = "old_text",
        alias = "old",
        alias = "target"
    )]
    pub old_str: String,
    /// Replacement text.
    #[serde(
        alias = "replacement_content",
        alias = "new_string",
        alias = "new_text",
        alias = "new",
        alias = "replacement"
    )]
    pub new_str: String,
    /// Optional 1-indexed start line.
    #[serde(default)]
    pub start_line: Option<usize>,
    /// Optional 1-indexed end line.
    #[serde(default)]
    pub end_line: Option<usize>,
    /// Expected match count (`None` = unique match).
    #[serde(default)]
    pub expected_count: Option<usize>,
    /// Replace all occurrences of `old_str` in the file (`false` = require unique match).
    #[serde(default)]
    pub replace_all: bool,
    /// Expected pre-edit SHA-256 hex (or prefix).
    #[serde(default)]
    pub expected_sha256: Option<String>,
}

/// Maximum number of match sites enumerated in an ambiguity diagnostic before eliding the rest.
///
/// Diagnostics are fed straight back into a context window, so the list is bounded;
/// the total count is always reported even when the enumeration is elided.
const MAX_ENUMERATED_MATCH_SITES: usize = 8;

/// Smallest meaningful value of [`EditFileArgs::expected_count`].
const MIN_EXPECTED_MATCH_COUNT: usize = 1;

/// Strongly typed result for the file edit tool (unified receipt per L98.D.1).
pub type EditFileResult = super::EditReceipt;

/// Sandboxed tool for replacing exact unique substrings in files within the sandbox root.
#[derive(Debug, Clone)]
pub struct EditFileTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl EditFileTool {
    /// Creates a new `EditFileTool` with the given sandbox.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_edit_file_description());

        Self { spec, sandbox }
    }

    /// Replaces `resolved_path` with `content` via a same-directory temporary file and
    /// a `rename`, carrying over the original file's permissions and fsyncing the parent
    /// directory so the replacement survives a crash (`L98.B.2`).
    fn perform_atomic_write(
        &self,
        resolved_path: &Path,
        content: &[u8],
        raw_path: &str,
        original_metadata: &fs::Metadata,
    ) -> Result<(), ToolError> {
        let parent = resolved_path
            .parent()
            .unwrap_or_else(|| self.sandbox.root());
        if !parent.exists() {
            fs::create_dir_all(parent).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed to create parent directories for '{raw_path}': {err}"),
            })?;
        }

        let rand_suffix = fast_rands::RomuDuoJrRand::new().next();
        let stem = resolved_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("edit");
        let tmp_path: PathBuf = parent.join(format!(".{stem}.tmp.{rand_suffix}"));

        let write_res = (|| -> Result<(), ToolError> {
            let mut options = fs::OpenOptions::new();
            options.create_new(true).write(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.custom_flags(libc::O_NOFOLLOW);
            }

            let mut file = options
                .open(&tmp_path)
                .map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!(
                        "failed to create temporary file for atomic edit of '{raw_path}': {err}"
                    ),
                })?;

            file.write_all(content)
                .map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!(
                        "failed to write content to temporary file for '{raw_path}': {err}"
                    ),
                })?;

            // A fresh temporary file is born with the process umask, so an atomic replace
            // would silently strip the executable bit (and any other mode bits) from the
            // file it stands in for. Carry the original permissions across explicitly.
            fs::set_permissions(&tmp_path, original_metadata.permissions()).map_err(|err| {
                ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!(
                        "failed preserving file permissions while editing '{raw_path}': {err}"
                    ),
                }
            })?;

            file.sync_data().map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed syncing edited content for '{raw_path}': {err}"),
            })?;

            Ok(())
        })();

        if let Err(err) = write_res {
            if tmp_path.exists()
                && let Err(cleanup_err) = fs::remove_file(&tmp_path)
            {
                tracing::warn!(
                    "failed to clean up temporary edit file {:?}: {cleanup_err}",
                    tmp_path
                );
            }
            return Err(err);
        }

        if let Err(err) = fs::rename(&tmp_path, resolved_path) {
            if tmp_path.exists()
                && let Err(cleanup_err) = fs::remove_file(&tmp_path)
            {
                tracing::warn!(
                    "failed to clean up temporary edit file {:?}: {cleanup_err}",
                    tmp_path
                );
            }
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed to atomically replace '{raw_path}': {err}"),
            });
        }

        Self::sync_parent_directory(parent);

        Ok(())
    }

    /// Flushes the directory entry created by the `rename` to stable storage.
    ///
    /// `sync_data` on the temporary file only durably persists its *contents*; without
    /// syncing the containing directory the rename itself can be lost on power failure,
    /// leaving the pre-edit file behind. The edit is already visible to every reader by
    /// this point, so a failure here is reported rather than raised: surfacing it as an
    /// error would invite the caller to re-apply an edit that already landed.
    #[cfg(unix)]
    fn sync_parent_directory(parent: &Path) {
        match fs::File::open(parent) {
            Ok(dir) => {
                if let Err(err) = dir.sync_all() {
                    tracing::warn!("failed to fsync parent directory {parent:?} after edit: {err}");
                }
            }
            Err(err) => {
                tracing::warn!("failed to open parent directory {parent:?} for fsync: {err}");
            }
        }
    }

    /// No-op on platforms without durable directory synchronisation.
    #[cfg(not(unix))]
    const fn sync_parent_directory(_parent: &Path) {}
}

crate::impl_rust_tool_for!(
    EditFileTool,
    EditFileArgs,
    crate::names::TOOL_NAME_EDIT_FILE,
    "Replace an exact unique substring in a file within the sandbox root.",
    crate::prompts::render_tool_edit_file_description
);

impl EditFileTool {
    /// Executes the exact substring replacement and returns the typed [`super::EditReceipt`].
    pub(crate) fn execute_receipt(
        &self,
        args: &serde_json::Value,
    ) -> Result<super::EditReceipt, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args =
            EditFileArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid edit_file arguments: {err}"),
            })?;

        self.execute_parsed_receipt(&parsed_args)
    }

    /// Executes the exact substring replacement from already-deserialized [`EditFileArgs`]
    /// and returns the typed [`super::EditReceipt`].
    pub(crate) fn execute_parsed_receipt(
        &self,
        parsed_args: &EditFileArgs,
    ) -> Result<super::EditReceipt, ToolError> {
        let raw_path = &parsed_args.path;
        let old_str = &parsed_args.old_str;

        if old_str.is_empty() {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "old_str cannot be empty; specify the exact substring to replace"
                    .to_owned(),
            });
        }

        if is_ferrislm_path(raw_path) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }

        let resolved_path = self.sandbox.resolve_read_path(self.name(), raw_path)?;
        let write_path = self.sandbox.resolve_write_path(self.name(), raw_path)?;

        match resolved_path.strip_prefix(self.sandbox.root()) {
            Ok(rel) => {
                if rel.starts_with(".ferrislm") {
                    return Err(ToolError::PermissionDenied {
                        name: self.name().clone(),
                        permission: Permission::WriteLocal,
                        reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
                    });
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, path = %resolved_path.display(), "Resolved edit path is not prefixed by sandbox root");
            }
        }

        let metadata = match fs::symlink_metadata(&resolved_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(ToolError::PermissionDenied {
                        name: self.name().clone(),
                        permission: Permission::WriteLocal,
                        reason: format!(
                            "cannot edit symlink '{raw_path}': symlinks are forbidden in sandbox"
                        ),
                    });
                }
                if !meta.file_type().is_file() {
                    return Err(ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("path '{raw_path}' is not a regular file"),
                    });
                }
                meta
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(ToolError::NotFound {
                    name: self.name().clone(),
                    detail: format!("file '{raw_path}' does not exist"),
                });
            }
            Err(err) => {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed to inspect metadata for '{raw_path}': {err}"),
                });
            }
        };

        if metadata.len() > MAX_EDITABLE_FILE_BYTES {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("file '{raw_path}' exceeds maximum editable size of 50 MiB"),
            });
        }

        let old_bytes = match fs::read(&resolved_path) {
            Ok(b) => b,
            Err(err) => {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed to read '{raw_path}': {err}"),
                });
            }
        };

        if old_bytes.contains(&0) {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!(
                    "file '{raw_path}' contains binary data (NUL bytes) and cannot be edited"
                ),
            });
        }

        let utf8_bom: &[u8] = b"\xef\xbb\xbf";
        let has_bom = old_bytes.starts_with(utf8_bom);
        let content_bytes = old_bytes.strip_prefix(utf8_bom).unwrap_or(&old_bytes);

        let old_content = match std::str::from_utf8(content_bytes) {
            Ok(s) => s.to_owned(),
            Err(utf8_err) => {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!(
                        "file '{raw_path}' contains non-UTF-8 data and cannot be edited: {utf8_err}"
                    ),
                });
            }
        };

        let crlf_count = old_content.matches("\r\n").count();
        let lf_count = old_content.matches('\n').count().saturating_sub(crlf_count);
        let dominant_crlf = crlf_count > lf_count;

        let _verified_sha = self.sandbox.ledger().verify_expected_sha256_for_branch(
            self.sandbox.branch_id(),
            self.name(),
            raw_path,
            Some(&old_bytes),
            parsed_args.expected_sha256.as_deref(),
        )?;

        let mut new_content =
            select_and_replace_matches(raw_path, &old_content, parsed_args, self.name())?;

        if dominant_crlf && !new_content.is_empty() {
            let normalized = new_content.replace("\r\n", "\n").replace('\n', "\r\n");
            new_content = normalized;
        }

        let mut final_bytes =
            Vec::with_capacity(if has_bom { utf8_bom.len() } else { 0 } + new_content.len());
        if has_bom {
            final_bytes.extend_from_slice(utf8_bom);
        }
        final_bytes.extend_from_slice(new_content.as_bytes());

        // No-op rejection: A call whose result is byte-identical to current content returns an error.
        if final_bytes == old_bytes {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!(
                    "edit produced no change: replacement produces byte-identical content for '{raw_path}' (no-op edit rejected)"
                ),
            });
        }

        let vcs_guard = self.sandbox.begin_vcs_tool_step(self.name().as_str(), None);

        self.perform_atomic_write(&write_path, &final_bytes, raw_path, &metadata)?;
        self.sandbox.verify_post_write(self.name(), &write_path)?;

        let revert_handle = self
            .sandbox
            .finish_vcs_tool_step(self.name().as_str(), vcs_guard);

        let unified_diff = compute_unified_diff(raw_path, &old_content, &new_content);
        let (lines_added, lines_removed) = count_diff_stats(&unified_diff);
        let mode = super::read_file_mode(&write_path);
        let actor = self.sandbox.effective_actor(self.name().as_str());
        let event = self.sandbox.ledger().record_write(
            raw_path,
            super::FileWriteKind::Edit,
            (Some(&old_bytes), &final_bytes),
            (lines_added, lines_removed),
            mode,
            actor,
        );
        let visualization = Some(ToolVisualizationPayload::FileDiff(
            FileDiffPayload::from_snapshots(
                raw_path,
                old_content,
                new_content.clone(),
                unified_diff.clone(),
            )
            .with_provenance(&event),
        ));

        let (bounded_diff, obs_key) =
            super::bound_unified_diff(&unified_diff, &self.sandbox, raw_path);

        Ok(super::EditReceipt {
            path: raw_path.to_owned(),
            bytes_written: final_bytes.len(),
            status: "edited".to_owned(),
            unified_diff: bounded_diff,
            lines_added,
            lines_removed,
            sha256: event.sha256().to_owned(),
            ledger_seq: event.seq,
            actor_badge: event.actor.display_badge(),
            observation_key: obs_key,
            append: false,
            files_modified: 1,
            hunks_applied: 1,
            max_line_drift: 0,
            files: Vec::new(),
            visualization,
            revert_handle,
        })
    }
}

impl Tool for EditFileTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let res = self.execute_receipt(args)?;
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing edit_file result: {err}"),
        })
    }
}

fn select_and_replace_matches(
    raw_path: &str,
    old_content: &str,
    parsed_args: &EditFileArgs,
    tool_name: &crate::types::ToolName,
) -> Result<String, ToolError> {
    let old_str = &parsed_args.old_str;
    let new_str = &parsed_args.new_str;

    let exact_matches: Vec<(usize, usize)> = old_content
        .match_indices(old_str)
        .map(|(i, s)| (i, i + s.len()))
        .collect();

    let all_matches: Vec<(usize, usize)> = if exact_matches.is_empty() {
        find_whitespace_tolerant_matches(old_content, old_str)
    } else {
        exact_matches
    };

    if all_matches.is_empty() {
        return Err(ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: format!("target content old_str was not found in '{raw_path}'"),
        });
    }

    let filter_by_range = |matches: Vec<(usize, usize)>| -> Vec<(usize, usize)> {
        if parsed_args.start_line.is_some() || parsed_args.end_line.is_some() {
            matches
                .into_iter()
                .filter(|&(start_byte, end_byte)| {
                    let prefix = old_content.get(..start_byte).unwrap_or("");
                    let span_str = old_content.get(start_byte..end_byte).unwrap_or("");
                    let match_start_line = prefix.matches('\n').count() + 1;
                    let match_end_line = match_start_line + span_str.matches('\n').count();
                    if let Some(start_line) = parsed_args.start_line
                        && match_start_line < start_line
                    {
                        return false;
                    }
                    if let Some(end_line) = parsed_args.end_line
                        && match_end_line > end_line
                    {
                        return false;
                    }
                    true
                })
                .collect()
        } else {
            matches
        }
    };

    let mut filtered_matches = filter_by_range(all_matches);
    if filtered_matches.is_empty() {
        filtered_matches = filter_by_range(find_whitespace_tolerant_matches(old_content, old_str));
    }

    if filtered_matches.is_empty() {
        return Err(ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: format!(
                "target content old_str was not found in '{raw_path}' within requested line range"
            ),
        });
    }

    let actual_count = filtered_matches.len();
    let expected_count = if parsed_args.replace_all && parsed_args.expected_count.is_none() {
        actual_count.max(MIN_EXPECTED_MATCH_COUNT)
    } else {
        parsed_args
            .expected_count
            .unwrap_or(MIN_EXPECTED_MATCH_COUNT)
    };

    if expected_count < MIN_EXPECTED_MATCH_COUNT {
        return Err(ToolError::InvalidArgs {
            name: tool_name.clone(),
            reason: format!(
                "expected_count must be at least {MIN_EXPECTED_MATCH_COUNT}; \
                 an edit that replaces nothing is never the intended operation"
            ),
        });
    }

    if actual_count != expected_count {
        return Err(ToolError::InvalidArgs {
            name: tool_name.clone(),
            reason: describe_count_mismatch(
                raw_path,
                old_content,
                &filtered_matches,
                expected_count,
                parsed_args.expected_count.is_some(),
            ),
        });
    }

    let selected_matches = filtered_matches;

    let mut new_content = String::with_capacity(
        old_content
            .len()
            .saturating_add(selected_matches.len().saturating_mul(new_str.len())),
    );
    let mut last_end = 0_usize;
    for &(start_byte, end_byte) in &selected_matches {
        if start_byte >= last_end {
            if let Some(prefix) = old_content.get(last_end..start_byte) {
                new_content.push_str(prefix);
            }
            new_content.push_str(new_str);
            last_end = end_byte;
        }
    }
    if let Some(suffix) = old_content.get(last_end..) {
        new_content.push_str(suffix);
    }
    Ok(new_content)
}

/// Returns the 1-indexed line number on which the byte offset `byte_offset` falls.
fn line_number_at(content: &str, byte_offset: usize) -> usize {
    content
        .get(..byte_offset)
        .unwrap_or(content)
        .matches('\n')
        .count()
        .saturating_add(1)
}

/// Renders the lines on which `matches` were found, eliding beyond [`MAX_ENUMERATED_MATCH_SITES`].
fn describe_match_sites(content: &str, matches: &[(usize, usize)]) -> String {
    let shown: Vec<String> = matches
        .iter()
        .take(MAX_ENUMERATED_MATCH_SITES)
        .map(|&(start_byte, _end_byte)| line_number_at(content, start_byte).to_string())
        .collect();
    let joined = shown.join(", ");
    match matches.len().checked_sub(shown.len()) {
        Some(0) | None => format!("line(s) {joined}"),
        Some(elided) => format!("line(s) {joined} and {elided} more"),
    }
}

/// Builds the diagnostic for a mismatch between the declared and the observed match count.
///
/// The caller is told the actual count *and* where the matches are, so the next attempt can
/// either restate `expected_count`, narrow the search with `start_line`/`end_line`, or widen
/// `old_str` with surrounding context — without another read of the file (`L98.A.1`).
fn describe_count_mismatch(
    raw_path: &str,
    old_content: &str,
    matches: &[(usize, usize)],
    expected_count: usize,
    was_declared: bool,
) -> String {
    let actual_count = matches.len();
    let sites = describe_match_sites(old_content, matches);
    if was_declared {
        format!(
            "expected_count {expected_count} does not match the {actual_count} occurrence(s) of \
             old_str in '{raw_path}' at {sites}; no changes were written. Restate expected_count \
             as {actual_count}, or narrow the search with start_line/end_line."
        )
    } else {
        format!(
            "target content old_str occurs {actual_count} times in '{raw_path}' at {sites}; it \
             must match uniquely. Add surrounding context to old_str, restrict the search with \
             start_line/end_line, or set expected_count to {actual_count} to replace every site."
        )
    }
}

fn normalize_horizontal_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Clone, Copy)]
struct LineSpan<'a> {
    start_byte: usize,
    end_byte_no_nl: usize,
    end_byte_with_nl: usize,
    text: &'a str,
}

fn collect_line_spans(content: &str) -> Vec<LineSpan<'_>> {
    let mut spans = Vec::new();
    let mut offset = 0_usize;
    for chunk in content.split_inclusive('\n') {
        let end_with_nl = offset.saturating_add(chunk.len());
        let trimmed_nl = chunk.strip_suffix('\n').unwrap_or(chunk);
        let trimmed_cr = trimmed_nl.strip_suffix('\r').unwrap_or(trimmed_nl);
        let end_no_nl = offset.saturating_add(trimmed_cr.len());
        spans.push(LineSpan {
            start_byte: offset,
            end_byte_no_nl: end_no_nl,
            end_byte_with_nl: end_with_nl,
            text: trimmed_cr,
        });
        offset = end_with_nl;
    }
    spans
}

fn tokenize_with_offsets(s: &str) -> Vec<(usize, usize, &str)> {
    let mut tokens = Vec::new();
    let mut in_token = false;
    let mut start = 0_usize;
    for (idx, ch) in s.char_indices() {
        if ch.is_whitespace() {
            if in_token {
                if let Some(sub) = s.get(start..idx) {
                    tokens.push((start, idx, sub));
                }
                in_token = false;
            }
        } else if !in_token {
            start = idx;
            in_token = true;
        }
    }
    if in_token && let Some(sub) = s.get(start..) {
        tokens.push((start, s.len(), sub));
    }
    tokens
}

fn find_whitespace_tolerant_matches(content: &str, old_str: &str) -> Vec<(usize, usize)> {
    let pat_lines: Vec<&str> = old_str.lines().collect();
    if pat_lines.is_empty() || pat_lines.iter().all(|l| l.trim().is_empty()) {
        return Vec::new();
    }
    let normalized_pat: Vec<String> = pat_lines
        .iter()
        .map(|l| normalize_horizontal_ws(l))
        .collect();
    let spans = collect_line_spans(content);
    let win_len = pat_lines.len();
    let mut matches = Vec::new();

    if win_len > 0 {
        for window in spans.windows(win_len) {
            let all_lines_match = window
                .iter()
                .zip(normalized_pat.iter())
                .all(|(span, norm_p)| normalize_horizontal_ws(span.text) == *norm_p);
            if all_lines_match
                && let (Some(first_span), Some(last_span)) = (window.first(), window.last())
            {
                let start = first_span.start_byte;
                let end = if old_str.ends_with('\n') {
                    last_span.end_byte_with_nl
                } else {
                    last_span.end_byte_no_nl
                };
                matches.push((start, end));
            }
        }
    }

    if matches.is_empty()
        && win_len == 1
        && let Some(&first_pat) = pat_lines.first()
    {
        let pat_tokens: Vec<&str> = first_pat.split_whitespace().collect();
        if !pat_tokens.is_empty() {
            for span in &spans {
                let line_tokens = tokenize_with_offsets(span.text);
                for tok_win in line_tokens.windows(pat_tokens.len()) {
                    let ok = tok_win
                        .iter()
                        .zip(pat_tokens.iter())
                        .all(|(lt, &pt)| lt.2 == pt);
                    if ok
                        && let (Some(first_tok), Some(last_tok)) = (tok_win.first(), tok_win.last())
                    {
                        let start = span.start_byte.saturating_add(first_tok.0);
                        let end = span.start_byte.saturating_add(last_tok.1);
                        matches.push((start, end));
                    }
                }
            }
        }
    }

    matches
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardening::edit_file::{
        ContextAwareReplacer, EditFileTool as HookedEditFileTool, apply_9_tier_fuzzy_cascade,
        strip_line_number_prefixes_if_present,
    };

    #[test]
    fn test_replace_all_line_prefix_stripping_and_ambiguity_guard()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let sandbox = FsSandbox::new(dir.path())?;
        let file_path = dir.path().join("demo.rs");
        fs::write(
            &file_path,
            "fn alpha() {\n    let x = 1;\n}\nfn beta() {\n    let x = 1;\n}\n",
        )?;

        // 1. Ambiguous single-occurrence edit must fail instead of guessing via Tier 8 ContextAware
        let tool = HookedEditFileTool::new(sandbox);
        let ambig_err = tool
            .execute_sync(&serde_json::json!({
                "path": "demo.rs",
                "old_str": "    let x = 1;",
                "new_str": "    let x = 2;"
            }))
            .expect_err("ambiguous duplicate old_str without replace_all or line_hint must fail");
        assert!(ambig_err.to_string().contains("occurs 2 times in "));
        assert!(
            ContextAwareReplacer::try_replace(
                "fn a() {\n    let x = 1;\n}\nfn b() {\n    let x = 1;\n}\n",
                "    let x = 1;",
                "    let x = 2;",
                None,
            )
            .is_none(),
            "ContextAwareReplacer must refuse tied duplicate windows when line_hint is None"
        );

        // 2. replace_all: true replaces both occurrences and round-trips through EditFileArgs
        let args_val = serde_json::json!({
            "path": "demo.rs",
            "old_str": "    let x = 1;",
            "new_str": "    let x = 9;",
            "replace_all": true
        });
        let parsed: EditFileArgs = serde_json::from_value(args_val.clone())?;
        assert!(parsed.replace_all);
        let _res = tool.execute_sync(&args_val)?;
        let updated = fs::read_to_string(&file_path)?;
        assert_eq!(updated.matches("let x = 9;").count(), 2);

        // 3. strip_line_number_prefixes_if_present strips sequential N: prefixes from file_read
        let stripped = strip_line_number_prefixes_if_present(
            "4: fn beta() {\n5:     let x = 9;\n6: }",
            "4: fn beta() {\n5:     let x = 42;\n6: }",
        );
        assert_eq!(
            stripped,
            Some((
                "fn beta() {\n    let x = 9;\n}".to_owned(),
                "fn beta() {\n    let x = 42;\n}".to_owned(),
                Some(4),
            ))
        );
        let cascade = apply_9_tier_fuzzy_cascade(
            &updated,
            "4: fn beta() {\n5:     let x = 9;\n6: }",
            "fn beta() {\n    let x = 42;\n}",
            false,
            None,
        )?;
        assert!(cascade.new_content.contains("let x = 42;"));
        Ok(())
    }
}
