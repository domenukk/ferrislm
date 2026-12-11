#![forbid(unsafe_code)]
//! Strongly typed interactive tool visualizations (`TODO L46.4`).
//!
//! Provides `CodeFilePreviewCard`, `DiffViewerCard`, and `SubagentTreeCard` payloads for Flutter and CLI surfaces.

use serde::{Deserialize, Serialize};

/// Classification of a single line inside a unified diff hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DiffLineKind {
    /// Unchanged context line (` `).
    Context,
    /// Added line (`+`).
    Added,
    /// Removed line (`-`).
    Removed,
}

/// A single line inside a [`DiffHunk`] with old/new line numbers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DiffHunkLine {
    /// Line change classification.
    pub kind: DiffLineKind,
    /// 1-indexed line number in the pre-edit snapshot, if present.
    pub line_number_before: Option<usize>,
    /// 1-indexed line number in the post-edit snapshot, if present.
    pub line_number_after: Option<usize>,
    /// Text content of the line (without the leading `+`/`-`/` ` prefix).
    pub text: String,
}

/// A parsed unified diff hunk (`@@ -a,b +c,d @@`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DiffHunk {
    /// Raw hunk header (`@@ -1,4 +1,5 @@`).
    pub header: String,
    /// Lines belonging to this hunk.
    pub lines: Vec<DiffHunkLine>,
}

/// Interactive code preview card payload (`CodeFilePreviewCard` in UI / ANSI box in CLI).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileViewPayload {
    /// Workspace-relative or canonical path of the file.
    pub path: String,
    /// File text content.
    pub content: String,
    /// 1-indexed first line shown.
    pub start_line: usize,
    /// 1-indexed last line shown.
    pub end_line: usize,
    /// Total number of lines in the file.
    pub total_lines: usize,
    /// Detected language identifier (e.g. `"rust"`, `"python"`, `"markdown"`).
    pub language: Option<String>,
    /// True if content was truncated due to byte budget limits.
    pub truncated: bool,
    /// Formatted actor/script provenance badge (e.g. `"🤖 Main Agent · file_read"` or `"🐍 Python #a1b2c3"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_badge: Option<String>,
    /// Owning agent identifier (`"main"` or `"subagent:<id>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    /// Script entrypoint when executed via embedded Python (`open(...)`, `replace_file_content`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_entrypoint: Option<String>,
    /// Short or full content SHA-256 hex digest at read time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Sequence number in the workspace [`super::fs::ledger::FileAccessLedger`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ledger_seq: Option<u64>,
}

/// Maximum UTF-8 byte budget for each snapshot/diff field embedded inside a [`ToolVisualizationPayload`]
/// so the parent tool result JSON never exceeds [`crate::tool::TOOL_RESULT_MAX_BYTES`] (`32 KiB`).
pub const MAX_VISUALIZATION_PREVIEW_BYTES: usize = 4_096;

/// Maximum number of diff lines retained across structured `hunks` inside a [`FileDiffPayload`].
pub const MAX_VISUALIZATION_DIFF_LINES: usize = 120;

fn truncate_utf8_on_char_boundary(input: &str, max_bytes: usize) -> (String, bool) {
    if input.len() <= max_bytes {
        return (input.to_owned(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    (input[..end].to_owned(), true)
}

impl FileViewPayload {
    /// Constructs a [`FileViewPayload`] from path and UTF-8 content.
    #[must_use]
    pub fn from_content(
        path: impl Into<String>,
        content: impl Into<String>,
        truncated: bool,
    ) -> Self {
        let path_str = path.into();
        let content_str = content.into();
        let total_lines = content_str.lines().count().max(1);
        let language = detect_language_from_path(&path_str);
        let (bounded_content, preview_truncated) =
            truncate_utf8_on_char_boundary(&content_str, MAX_VISUALIZATION_PREVIEW_BYTES);
        let shown_lines = bounded_content.lines().count().max(1);
        Self {
            path: path_str,
            content: bounded_content,
            start_line: 1,
            end_line: shown_lines.min(total_lines),
            total_lines,
            language,
            truncated: truncated || preview_truncated,
            actor_badge: None,
            agent_id: None,
            script_entrypoint: None,
            sha256: None,
            ledger_seq: None,
        }
    }

    /// Attaches [`super::fs::ledger::FileAccessEvent`] provenance metadata to this preview card.
    #[must_use]
    pub fn with_provenance(mut self, event: &super::fs::ledger::FileAccessEvent) -> Self {
        self.actor_badge = Some(event.actor.display_badge());
        self.agent_id = Some(event.actor.agent_id.clone());
        self.script_entrypoint = event.actor.script.as_ref().map(|s| s.entrypoint.clone());
        self.sha256 = Some(event.short_sha256().to_owned());
        self.ledger_seq = Some(event.seq);
        self
    }
}

/// Interactive diff viewer card payload (`DiffViewerCard` with green/red hunks & one-click revert).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileDiffPayload {
    /// Target file path.
    pub path: String,
    /// Complete pre-edit file content snapshot (enables one-click `"Revert Change"`).
    pub before_content: String,
    /// Complete post-edit file content snapshot.
    pub after_content: String,
    /// Unified diff text.
    pub unified_diff: String,
    /// Structured diff hunks for green/red highlighting.
    pub hunks: Vec<DiffHunk>,
    /// Number of lines added (`+`).
    pub lines_added: usize,
    /// Number of lines removed (`-`).
    pub lines_removed: usize,
    /// Whether this change can be reverted in one click.
    pub can_revert: bool,
    /// Formatted actor/script provenance badge (e.g. `"🤖 Main Agent · edit_file"` or `"🐍 Python #a1b2c3"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_badge: Option<String>,
    /// Owning agent identifier (`"main"` or `"subagent:<id>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    /// Script entrypoint when executed via embedded Python (`open(...)`, `replace_file_content`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_entrypoint: Option<String>,
    /// Post-edit content SHA-256 hex digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Sequence number in the workspace [`super::fs::ledger::FileAccessLedger`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ledger_seq: Option<u64>,
}

impl FileDiffPayload {
    /// Builds a [`FileDiffPayload`] with parsed unified diff hunks and line statistics.
    #[must_use]
    pub fn from_snapshots(
        path: impl Into<String>,
        before_content: impl Into<String>,
        after_content: impl Into<String>,
        unified_diff: impl Into<String>,
    ) -> Self {
        let path_str = path.into();
        let before_str = before_content.into();
        let after_str = after_content.into();
        let diff_str = unified_diff.into();
        let (mut hunks, lines_added, lines_removed) = parse_unified_diff_hunks(&diff_str);
        let mut remaining_lines = MAX_VISUALIZATION_DIFF_LINES;
        hunks.retain_mut(|hunk| {
            if remaining_lines == 0 {
                return false;
            }
            if hunk.lines.len() > remaining_lines {
                hunk.lines.truncate(remaining_lines);
            }
            remaining_lines = remaining_lines.saturating_sub(hunk.lines.len());
            true
        });
        let (bounded_before, _) =
            truncate_utf8_on_char_boundary(&before_str, MAX_VISUALIZATION_PREVIEW_BYTES);
        let (bounded_after, _) =
            truncate_utf8_on_char_boundary(&after_str, MAX_VISUALIZATION_PREVIEW_BYTES);
        let (bounded_diff, _) =
            truncate_utf8_on_char_boundary(&diff_str, MAX_VISUALIZATION_PREVIEW_BYTES);
        Self {
            path: path_str,
            before_content: bounded_before,
            after_content: bounded_after,
            unified_diff: bounded_diff,
            hunks,
            lines_added,
            lines_removed,
            can_revert: true,
            actor_badge: None,
            agent_id: None,
            script_entrypoint: None,
            sha256: None,
            ledger_seq: None,
        }
    }

    /// Attaches [`super::fs::ledger::FileAccessEvent`] provenance metadata to this diff card.
    #[must_use]
    pub fn with_provenance(mut self, event: &super::fs::ledger::FileAccessEvent) -> Self {
        self.actor_badge = Some(event.actor.display_badge());
        self.agent_id = Some(event.actor.agent_id.clone());
        self.script_entrypoint = event.actor.script.as_ref().map(|s| s.entrypoint.clone());
        self.sha256 = Some(event.short_sha256().to_owned());
        self.ledger_seq = Some(event.seq);
        self
    }
}

/// Interactive shell execution visualization payload (`ShellCommandCard` in UI / CLI).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ShellCommandPayload {
    /// Executed command line string.
    pub command: String,
    /// Working directory, if specified.
    pub cwd: Option<String>,
    /// Process exit code (`0` on success).
    pub exit_code: i32,
    /// Captured standard output.
    pub stdout: String,
    /// Captured standard error.
    pub stderr: String,
    /// Execution duration in milliseconds.
    pub duration_ms: u64,
    /// Whether output was truncated.
    pub truncated: bool,
}

/// Node entry within [`SubagentTreePayload`] (`SubagentTreeCard` in UI / CLI).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SubagentTreeNode {
    /// Unique subagent run identifier.
    pub subagent_id: String,
    /// Assigned role title.
    pub role: String,
    /// Model tier (`fast`, `reasoning`, `inherit`).
    pub model_tier: String,
    /// Live status badge string (`running`, `completed`, `failed`, `cancelled_by_user`).
    pub status: String,
    /// Live decode speed in tokens/sec.
    pub tokens_per_sec: f64,
    /// Expandable step log lines.
    pub step_logs: Vec<String>,
    /// True if the individual `[⏹ Stop]` button is active for this subagent.
    pub can_stop: bool,
}

/// Interactive subagent hierarchy tree visualization (`SubagentTreeCard`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SubagentTreePayload {
    /// Parent orchestrator run identifier.
    pub parent_run_id: String,
    /// Child subagent nodes with live status badges and individual stop controls.
    pub nodes: Vec<SubagentTreeNode>,
}

/// Strongly typed visualization payload emitted by built-in tools (`L46.4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToolVisualizationPayload {
    /// File preview card with line numbers (`CodeFilePreviewCard`).
    FileView(FileViewPayload),
    /// Unified diff viewer card with green/red highlighting and revert (`DiffViewerCard`).
    FileDiff(FileDiffPayload),
    /// Shell execution card with exit status and stdout/stderr streams.
    ShellCommand(ShellCommandPayload),
    /// Subagent tree card with live status badges and individual `[⏹ Stop]` buttons (`SubagentTreeCard`).
    SubagentTree(SubagentTreePayload),
}

fn detect_language_from_path(path: &str) -> Option<String> {
    let ext = path.rsplit_once('.')?.1.to_ascii_lowercase();
    let lang = match ext.as_str() {
        "rs" => "rust",
        "py" => "python",
        "js" | "mjs" => "javascript",
        "ts" | "tsx" => "typescript",
        "md" => "markdown",
        "toml" => "toml",
        "json" => "json",
        "yaml" | "yml" => "yaml",
        "html" | "htm" => "html",
        "css" => "css",
        "sh" | "bash" => "bash",
        "wgsl" => "wgsl",
        "dart" => "dart",
        _ => return None,
    };
    Some(lang.to_owned())
}

fn parse_unified_diff_hunks(unified_diff: &str) -> (Vec<DiffHunk>, usize, usize) {
    let mut hunks = Vec::new();
    let mut current_lines = Vec::new();
    let mut current_header = String::new();
    let mut old_line = 1usize;
    let mut new_line = 1usize;
    let mut added = 0usize;
    let mut removed = 0usize;

    for raw_line in unified_diff.lines() {
        if raw_line.starts_with("--- ") || raw_line.starts_with("+++ ") {
            continue;
        }
        if raw_line.starts_with("@@") {
            if !current_header.is_empty() || !current_lines.is_empty() {
                hunks.push(DiffHunk {
                    header: current_header.clone(),
                    lines: std::mem::take(&mut current_lines),
                });
            }
            raw_line.clone_into(&mut current_header);
            old_line = 1;
            new_line = 1;
            continue;
        }
        if let Some(rest) = raw_line.strip_prefix('+') {
            added += 1;
            current_lines.push(DiffHunkLine {
                kind: DiffLineKind::Added,
                line_number_before: None,
                line_number_after: Some(new_line),
                text: rest.to_owned(),
            });
            new_line += 1;
        } else if let Some(rest) = raw_line.strip_prefix('-') {
            removed += 1;
            current_lines.push(DiffHunkLine {
                kind: DiffLineKind::Removed,
                line_number_before: Some(old_line),
                line_number_after: None,
                text: rest.to_owned(),
            });
            old_line += 1;
        } else {
            let text = raw_line.strip_prefix(' ').unwrap_or(raw_line).to_owned();
            current_lines.push(DiffHunkLine {
                kind: DiffLineKind::Context,
                line_number_before: Some(old_line),
                line_number_after: Some(new_line),
                text,
            });
            old_line += 1;
            new_line += 1;
        }
    }

    if !current_header.is_empty() || !current_lines.is_empty() {
        if current_header.is_empty() {
            "@@ -1 +1 @@".clone_into(&mut current_header);
        }
        hunks.push(DiffHunk {
            header: current_header,
            lines: current_lines,
        });
    }

    (hunks, added, removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_file_view_and_diff_visualization_payloads() {
        let view = FileViewPayload::from_content(
            "src/main.rs",
            "fn main() {\n    println!(\"hi\");\n}",
            false,
        );
        assert_eq!(view.language.as_deref(), Some("rust"));
        assert_eq!(view.start_line, 1);
        assert_eq!(view.end_line, 3);

        let diff_text = "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,2 +1,2 @@\n-fn old() {}\n+fn new() {}\n fn keep() {}";
        let diff = FileDiffPayload::from_snapshots(
            "src/main.rs",
            "fn old() {}\nfn keep() {}",
            "fn new() {}\nfn keep() {}",
            diff_text,
        );
        assert_eq!(diff.lines_added, 1);
        assert_eq!(diff.lines_removed, 1);
        assert!(diff.can_revert);
        assert_eq!(diff.hunks.len(), 1);
        assert_eq!(diff.hunks.first().map(|h| h.lines.len()), Some(3));
    }
}
