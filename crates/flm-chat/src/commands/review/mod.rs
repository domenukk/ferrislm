use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    hex,
    types::{ApprovalId, RunId, TurnId},
};
/// Status of a proposed file change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChangeReviewStatus {
    /// Change is pending approval from the user.
    PendingApproval,
    /// Change was explicitly approved.
    Approved {
        /// The approval identifier.
        approval_id: ApprovalId,
    },
    /// Change was rejected by the user.
    Rejected {
        /// Reason for rejection.
        reason: String,
    },
    /// Change was applied unconditionally (yolo mode).
    AppliedYolo,
}
/// A proposed file change to be reviewed by the user.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProposedFileChange {
    /// Unique identifier for this change proposal.
    pub change_id: String,
    /// Turn in which the change was proposed.
    pub turn_id: TurnId,
    /// Run identifier proposing the change.
    pub run_id: RunId,
    /// Absolute or relative path to the modified file.
    pub file_path: String,
    /// Old content of the file, if any.
    pub old_content: Option<String>,
    /// New content to apply.
    pub new_content: String,
    /// A pre-computed unified diff.
    pub unified_diff: String,
    /// Review status of this change.
    pub status: ChangeReviewStatus,
}
/// Allows indexing and retrieving file changes efficiently.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeSet {
    /// Changes indexed by `turn_id`.
    pub by_turn_id: HashMap<TurnId, Vec<String>>,
    /// Changes indexed by `run_id`.
    pub by_run_id: HashMap<RunId, Vec<String>>,
    /// Changes indexed by `approval_id`.
    pub by_approval_id: HashMap<ApprovalId, Vec<String>>,
    /// Changes indexed by `change_id`.
    pub by_change_id: HashMap<String, ProposedFileChange>,
}

impl FileChangeSet {
    /// Inserts a new change proposal into all indices.
    pub fn insert(&mut self, change: ProposedFileChange) {
        let change_id = change.change_id.clone();
        self.by_turn_id
            .entry(change.turn_id.clone())
            .or_default()
            .push(change_id.clone());
        self.by_run_id
            .entry(change.run_id.clone())
            .or_default()
            .push(change_id.clone());
        if let ChangeReviewStatus::Approved { ref approval_id } = change.status {
            self.by_approval_id
                .entry(approval_id.clone())
                .or_default()
                .push(change_id.clone());
        }
        self.by_change_id.insert(change_id, change);
    }
}
/// Specify what to revert in the change set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RevertTarget {
    /// Revert all changes in the change set.
    All,
    /// Revert all changes in a single file by path.
    File(String),
    /// Revert a specific hunk in a file.
    Hunk {
        /// File path.
        file_path: String,
        /// Hunk index (0-indexed).
        hunk_index: usize,
    },
    /// Revert a specific hunk in a file.
    SingleHunk {
        /// File path.
        file_path: String,
        /// Hunk index.
        hunk_index: usize,
    },
    /// Revert all changes in a single file.
    SingleFile {
        /// File path.
        file_path: String,
    },
    /// Revert all changes in a given turn.
    WholeTurn {
        /// Turn ID to revert.
        turn_id: TurnId,
    },
}

fn invert_unified_diff(diff: &str) -> String {
    let mut out = Vec::new();
    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("---") {
            out.push(format!("+++{rest}"));
        } else if let Some(rest) = line.strip_prefix("+++") {
            out.push(format!("---{rest}"));
        } else if let Some(rest) = line.strip_prefix('+') {
            out.push(format!("-{rest}"));
        } else if let Some(rest) = line.strip_prefix('-') {
            out.push(format!("+{rest}"));
        } else {
            out.push(line.to_owned());
        }
    }
    out.join(
        "
",
    )
}

fn invert_full_file_change(change: &ProposedFileChange) -> ProposedFileChange {
    let mut reverted_new = String::new();
    if let Some(old) = &change.old_content {
        reverted_new.clone_from(old);
    }
    let reverted_old = Some(change.new_content.clone());
    ProposedFileChange {
        change_id: format!("revert_{}", change.change_id),
        turn_id: change.turn_id.clone(),
        run_id: change.run_id.clone(),
        file_path: change.file_path.clone(),
        old_content: reverted_old,
        new_content: reverted_new,
        unified_diff: invert_unified_diff(&change.unified_diff),
        status: ChangeReviewStatus::PendingApproval,
    }
}

fn invert_single_hunk_change(
    change: &ProposedFileChange,
    hunk_index: usize,
) -> Option<ProposedFileChange> {
    let old_str = change.old_content.as_deref().unwrap_or("");
    let new_str = change.new_content.as_str();
    let old_lines: Vec<&str> = old_str.lines().collect();
    let new_lines: Vec<&str> = new_str.lines().collect();
    // Compute LCS edit hunks from old_lines -> new_lines
    let n = old_lines.len();
    let m = new_lines.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            let val = if old_lines.get(i) == new_lines.get(j) {
                dp.get(i + 1).and_then(|row| row.get(j + 1)).copied()? + 1
            } else {
                let down = dp.get(i + 1).and_then(|row| row.get(j)).copied()?;
                let right = dp.get(i).and_then(|row| row.get(j + 1)).copied()?;
                down.max(right)
            };
            *dp.get_mut(i)?.get_mut(j)? = val;
        }
    }
    let mut anchors = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if old_lines.get(i) == new_lines.get(j) {
            anchors.push((i, j));
            i += 1;
            j += 1;
        } else if dp.get(i + 1).and_then(|row| row.get(j)).copied()?
            >= dp.get(i).and_then(|row| row.get(j + 1)).copied()?
        {
            i += 1;
        } else {
            j += 1;
        }
    }
    let mut hunks: Vec<(usize, usize, usize, usize)> = Vec::new();
    let (mut prev_o, mut prev_n) = (0usize, 0usize);
    for (o_idx, n_idx) in anchors {
        if o_idx > prev_o || n_idx > prev_n {
            hunks.push((prev_o, o_idx, prev_n, n_idx));
        }
        prev_o = o_idx + 1;
        prev_n = n_idx + 1;
    }
    if prev_o < n || prev_n < m {
        hunks.push((prev_o, n, prev_n, m));
    }
    if hunks.is_empty() {
        return None;
    }
    let &(o_start, o_end, n_start, n_end) = hunks.get(hunk_index)?;
    if hunks.len() == 1 {
        return Some(invert_full_file_change(change));
    }
    let mut reverted_lines: Vec<&str> = Vec::new();
    reverted_lines.extend_from_slice(new_lines.get(..n_start)?);
    reverted_lines.extend_from_slice(old_lines.get(o_start..o_end)?);
    reverted_lines.extend_from_slice(new_lines.get(n_end..)?);
    let mut reverted_new = reverted_lines.join("\n");
    if new_str.ends_with('\n') && !reverted_new.is_empty() {
        reverted_new.push('\n');
    }
    let mut diff_lines = Vec::new();
    for &removed_new in new_lines.get(n_start..n_end)? {
        diff_lines.push(format!("-{removed_new}"));
    }
    for &restored_old in old_lines.get(o_start..o_end)? {
        diff_lines.push(format!("+{restored_old}"));
    }
    Some(ProposedFileChange {
        change_id: format!("revert_{}_hunk_{hunk_index}", change.change_id),
        turn_id: change.turn_id.clone(),
        run_id: change.run_id.clone(),
        file_path: change.file_path.clone(),
        old_content: Some(change.new_content.clone()),
        new_content: reverted_new,
        unified_diff: diff_lines.join("\n"),
        status: ChangeReviewStatus::PendingApproval,
    })
}
/// Reverts changes in the change set and returns a new set of changes representing the revert.
#[must_use]
pub fn revert_change_set(
    change_set: &FileChangeSet,
    target: RevertTarget,
) -> Vec<ProposedFileChange> {
    let mut ordered: Vec<&ProposedFileChange> = change_set.by_change_id.values().collect();
    ordered.sort_by(|a, b| (&a.file_path, &a.change_id).cmp(&(&b.file_path, &b.change_id)));
    match target {
        RevertTarget::All => ordered.into_iter().map(invert_full_file_change).collect(),
        RevertTarget::WholeTurn { turn_id } => {
            if let Some(ids) = change_set.by_turn_id.get(&turn_id) {
                ids.iter()
                    .filter_map(|id| change_set.by_change_id.get(id))
                    .map(invert_full_file_change)
                    .collect()
            } else {
                Vec::new()
            }
        }
        RevertTarget::File(target_path)
        | RevertTarget::SingleFile {
            file_path: target_path,
        } => ordered
            .into_iter()
            .filter(|c| c.file_path == target_path)
            .map(invert_full_file_change)
            .collect(),
        RevertTarget::Hunk {
            file_path,
            hunk_index,
        }
        | RevertTarget::SingleHunk {
            file_path,
            hunk_index,
        } => ordered
            .into_iter()
            .filter(|c| c.file_path == file_path)
            .filter_map(|c| invert_single_hunk_change(c, hunk_index))
            .collect(),
    }
}
/// State of a review comment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CommentState {
    /// Active comment.
    Active,
    /// Obsolete comment due to code line changing.
    Obsolete,
}
/// Line-anchored review comment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewComment {
    /// Unique identifier for the comment.
    pub comment_id: String,
    /// Path of the file being commented on.
    pub file_path: String,
    /// Start line (1-indexed).
    pub start_line: usize,
    /// End line (1-indexed).
    pub end_line: usize,
    /// Hash of the lines referenced at creation time.
    pub anchored_content_hash: String,
    /// Author name.
    pub author: String,
    /// Body of the comment.
    pub body: String,
    /// Current state of the comment.
    pub state: CommentState,
}
/// Helper to compute hash of consecutive lines.
fn hash_lines(content: &str, start_line: usize, end_line: usize) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let mut hasher = Sha256::new();
    for i in start_line..=end_line {
        if let Some(&line) = lines.get(i.saturating_sub(1)) {
            hasher.update(line.as_bytes());
            hasher.update(b"\n");
        }
    }
    hex::encode_lower(hasher.finalize().as_slice())
}
/// Re-checks `ReviewComment` anchors against new file content, marking obsolete if changed.
pub fn update_comment_anchors(comments: &mut [ReviewComment], new_file_content: &str) {
    for comment in comments.iter_mut() {
        if comment.state == CommentState::Obsolete {
            continue;
        }
        let current_hash = hash_lines(new_file_content, comment.start_line, comment.end_line);
        if current_hash != comment.anchored_content_hash {
            comment.state = CommentState::Obsolete;
        }
    }
}
/// Wire name of the verdict requesting further modifications.
pub const REVIEW_VERDICT_REQUEST_CHANGES: &str = "RequestChanges";
/// Wire name of the approving verdict.
pub const REVIEW_VERDICT_APPROVE: &str = "Approve";
/// Wire name of the comment-only verdict.
pub const REVIEW_VERDICT_COMMENT_ONLY: &str = "CommentOnly";
/// Opening tag of the tainted review-feedback block.
const FEEDBACK_BLOCK_OPEN_TAG: &str = "<review_feedback taint=\"user_review\">\n";
/// Closing tag of the tainted review-feedback block.
const FEEDBACK_BLOCK_CLOSE_TAG: &str = "</review_feedback>";
/// Label introducing the verdict line.
const VERDICT_LINE_LABEL: &str = "Verdict: ";
/// Label introducing the summary line.
const SUMMARY_LINE_LABEL: &str = "Summary: ";
/// Label introducing a line-anchored comment.
const COMMENT_LINE_LABEL: &str = "Comment on ";
/// Separator between a commented file path and its line range.
const COMMENT_PATH_SEPARATOR: char = ':';
/// Separator between the first and last line of a comment range.
const COMMENT_RANGE_SEPARATOR: char = '-';
/// Separator between a comment's line range and its author.
const COMMENT_AUTHOR_SEPARATOR: &str = " by ";
/// Terminator of a comment header, before the comment body.
const COMMENT_HEADER_TERMINATOR: char = ':';
/// Line terminator used throughout the tainted block.
const LINE_TERMINATOR: char = '\n';
/// Final verdict of a manual review round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReviewVerdict {
    /// User requested modifications.
    RequestChanges,
    /// User approved the changes.
    Approve,
    /// User left comments without an explicit block or approval.
    CommentOnly,
}

impl ReviewVerdict {
    /// Returns the static string representation of the verdict.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RequestChanges => REVIEW_VERDICT_REQUEST_CHANGES,
            Self::Approve => REVIEW_VERDICT_APPROVE,
            Self::CommentOnly => REVIEW_VERDICT_COMMENT_ONLY,
        }
    }
}
/// Aggregated user review on a proposed change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewFeedback {
    /// Final verdict given by user.
    pub verdict: ReviewVerdict,
    /// High-level summary of review.
    pub summary: String,
    /// Individual line comments appended.
    pub comments: Vec<ReviewComment>,
}

impl ReviewFeedback {
    /// Formats the review feedback into a tainted block for the LLM prompt.
    #[must_use]
    pub fn to_tainted_prompt_block(&self) -> String {
        let mut out = String::new();
        out.push_str(FEEDBACK_BLOCK_OPEN_TAG);
        out.push_str(VERDICT_LINE_LABEL);
        out.push_str(self.verdict.as_str());
        out.push(LINE_TERMINATOR);
        out.push_str(SUMMARY_LINE_LABEL);
        out.push_str(&flm_agent::prompts::sanitize_prompt_interpolation(
            &self.summary,
        ));
        out.push(LINE_TERMINATOR);
        for comment in &self.comments {
            if comment.state == CommentState::Active {
                Self::push_comment(&mut out, comment);
            }
        }
        out.push_str(FEEDBACK_BLOCK_CLOSE_TAG);
        out
    }
    /// Appends one line-anchored comment, header and body, to the tainted block.
    fn push_comment(out: &mut String, comment: &ReviewComment) {
        out.push_str(COMMENT_LINE_LABEL);
        out.push_str(&flm_agent::prompts::sanitize_prompt_interpolation(
            &comment.file_path,
        ));
        out.push(COMMENT_PATH_SEPARATOR);
        Self::push_line_number(out, comment.start_line);
        out.push(COMMENT_RANGE_SEPARATOR);
        Self::push_line_number(out, comment.end_line);
        out.push_str(COMMENT_AUTHOR_SEPARATOR);
        out.push_str(&flm_agent::prompts::sanitize_prompt_interpolation(
            &comment.author,
        ));
        out.push(COMMENT_HEADER_TERMINATOR);
        out.push(LINE_TERMINATOR);
        out.push_str(&flm_agent::prompts::sanitize_prompt_interpolation(
            &comment.body,
        ));
        out.push(LINE_TERMINATOR);
    }
    /// Appends a decimal line number without an intermediate allocation.
    fn push_line_number(out: &mut String, line: usize) {
        use std::fmt::Write as _;
        if let Err(err) = write!(out, "{line}") {
            tracing::error!(?err, "failed to format review comment line number");
        }
    }
}

#[derive(Default)]
struct FileStats {
    added: usize,
    deleted: usize,
    hunks: usize,
}
const REVIEW_PATTERNS: &[&str] = &[
    ".unwrap()",
    ".expect(",
    "panic!(",
    concat!("todo", "!("),
    concat!("unimplemented", "!("),
    concat!("#[", "allow"),
    "unsafe ",
    "FIXME",
    "TODO",
];
fn parse_hunk_start_line(hunk_header: &str) -> Option<usize> {
    let idx = hunk_header.find(" @@")?;
    let ranges = &hunk_header[..idx];
    let second_part = ranges.split_whitespace().nth(1)?;
    let start = second_part.strip_prefix('+').unwrap_or(second_part);
    let first_part = start.split(',').next().unwrap_or("0");
    let start_line = match first_part.parse::<usize>() {
        Ok(num) => num,
        Err(e) => {
            tracing::warn!(target: "review", error = ?e, "failed to parse hunk start line");
            0
        }
    };
    Some(start_line)
}

fn collect_diff_stats_and_findings(
    diff_str: &str,
) -> (HashMap<String, FileStats>, Vec<String>, usize, usize) {
    let mut stats: HashMap<String, FileStats> = HashMap::new();
    let mut findings: Vec<String> = Vec::new();
    let mut current_file = String::new();
    let mut current_line_num = 0;
    let mut total_added = 0;
    let mut num_files_touched = 0;
    for line in diff_str.lines() {
        if let Some(stripped) = line.strip_prefix("+++ b/") {
            stripped.clone_into(&mut current_file);
            stats.entry(current_file.clone()).or_default();
            num_files_touched += 1;
        } else if line.starts_with("--- ") {
            // ignore
        } else if let Some(hunk_header) = line.strip_prefix("@@ ") {
            if let Some(start_line) = parse_hunk_start_line(hunk_header) {
                current_line_num = start_line;
                if !current_file.is_empty() {
                    stats
                        .entry(current_file.clone())
                        .and_modify(|s| s.hunks += 1);
                }
            }
        } else if line.starts_with('+') && !line.starts_with("+++") {
            if !current_file.is_empty() {
                stats.entry(current_file.clone()).and_modify(|s| {
                    s.added += 1;
                    total_added += 1;
                });
                for pat in REVIEW_PATTERNS {
                    if line.contains(pat) {
                        findings.push(format!("{current_file}:{current_line_num}: found `{pat}`"));
                    }
                }
            }
            current_line_num += 1;
        } else if line.starts_with('-') && !line.starts_with("---") {
            if !current_file.is_empty() {
                stats
                    .entry(current_file.clone())
                    .and_modify(|s| s.deleted += 1);
            }
        } else if !line.starts_with('\\') && !line.starts_with("diff") && !line.starts_with("index")
        {
            current_line_num += 1;
        }
    }
    (stats, findings, total_added, num_files_touched)
}

/// Analyzes a diff string and formats a review report
#[must_use]
pub fn analyze_review_diff(diff_str: &str, msgs_len: usize) -> String {
    if diff_str.trim().is_empty() {
        return format!("Reviewing {msgs_len} messages...\nNo recent changes detected.");
    }
    let (stats, findings, total_added, num_files_touched) =
        collect_diff_stats_and_findings(diff_str);
    let mut out = format!(
        "Reviewing {msgs_len} messages...\nRecent changes pending review.\n\n### Changed Files\n"
    );
    let mut sorted_files: Vec<_> = stats.keys().collect();
    sorted_files.sort();
    for f in sorted_files {
        if let Some(s) = stats.get(f) {
            out.push_str("- ");
            out.push_str(f);
            out.push_str(": +");
            out.push_str(&s.added.to_string());
            out.push_str(" / -");
            out.push_str(&s.deleted.to_string());
            out.push_str(" (");
            out.push_str(&s.hunks.to_string());
            out.push_str(" hunks)\n");
        }
    }
    out.push_str("\n### Findings\n");
    if findings.is_empty() {
        out.push_str("0 flagged constructs across ");
        out.push_str(&total_added.to_string());
        out.push_str(" added lines.\n");
    } else {
        for f in findings {
            out.push_str("- ");
            out.push_str(&f);
            out.push('\n');
        }
    }
    let risk = if total_added > 200 || num_files_touched > 5 {
        "High (large diff or many files)"
    } else if total_added > 50 || num_files_touched > 2 {
        "Medium"
    } else {
        "Low"
    };
    out.push_str("\n### Risk Assessment\nRisk: ");
    out.push_str(risk);
    out.push('\n');
    out
}
/// Default git revision ref audited by `/security-review` when omitted (`L78.E.1`).
pub const DEFAULT_SECURITY_REVIEW_BASE_REF: &str = "HEAD";
/// Scope selector for `/review [scope] [--fix] [--ultra]` (`L78.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReviewScope {
    /// Staged index changes (`git diff --cached`).
    Staged,
    /// Unstaged working tree changes (`git diff`).
    #[default]
    Unstaged,
    /// Diff against a target branch (`branch:<name>`).
    Branch(String),
    /// Diff of a specific commit (`commit:<sha>`).
    Commit(String),
}

impl ReviewScope {
    /// Parses a single CLI scope token (`staged`, `unstaged`, `branch:<name>`, `commit:<sha>`).
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        let trimmed = token.trim();
        if trimmed.eq_ignore_ascii_case("staged") {
            Some(Self::Staged)
        } else if trimmed.eq_ignore_ascii_case("unstaged") {
            Some(Self::Unstaged)
        } else if let Some(branch) = trimmed.strip_prefix("branch:") {
            let b = branch.trim();
            if b.is_empty() || b.starts_with('-') {
                None
            } else {
                Some(Self::Branch(b.to_owned()))
            }
        } else if let Some(commit) = trimmed.strip_prefix("commit:") {
            let c = commit.trim();
            if c.is_empty() || c.starts_with('-') {
                None
            } else {
                Some(Self::Commit(c.to_owned()))
            }
        } else {
            None
        }
    }
    /// Returns a human-readable label for this scope.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Staged => "staged".to_owned(),
            Self::Unstaged => "unstaged".to_owned(),
            Self::Branch(b) => format!("branch:{b}"),
            Self::Commit(c) => format!("commit:{c}"),
        }
    }
}
/// Parsed command arguments for `/review [scope] [--fix] [--ultra]` (`L78.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ReviewCommandArgs {
    /// Selected diff scope.
    pub scope: ReviewScope,
    /// Whether `--fix` auto-remediation was requested.
    pub fix: bool,
    /// Whether `--ultra` multi-pass inspection was requested.
    pub ultra: bool,
}

impl ReviewCommandArgs {
    /// Parses `/review` arguments from a raw argument string.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let mut scope = ReviewScope::Unstaged;
        let mut fix = false;
        let mut ultra = false;
        for token in raw.split_whitespace() {
            if token == "--fix" {
                fix = true;
            } else if token == "--ultra" {
                ultra = true;
            } else if let Some(parsed_scope) = ReviewScope::parse_token(token) {
                scope = parsed_scope;
            }
        }
        Self { scope, fix, ultra }
    }
}
/// Severity level for [`ReviewFinding`] and [`SecurityFinding`] (`L78.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingSeverity {
    /// Informational note.
    Info,
    /// Low risk finding.
    Low,
    /// Medium risk finding.
    Medium,
    /// High severity defect.
    High,
    /// Critical blocker or security vulnerability.
    Critical,
}
/// Category classification for [`ReviewFinding`] (`L78.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewCategory {
    /// Logic bug or incorrect behavior.
    Bug,
    /// Unhandled edge case or panic path.
    EdgeCase,
    /// Allocation or algorithmic inefficiency.
    Performance,
    /// Type safety, magic number, or lint hygiene.
    TypeHygiene,
    /// Security boundary issue.
    Security,
    /// Readability or maintainability issue.
    Maintainability,
}
/// Structured line-anchored finding produced by model-driven `/review` (`L78.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewFinding {
    /// Relative workspace file path.
    pub file: String,
    /// 1-indexed start line number in the post-diff file.
    pub start_line: usize,
    /// 1-indexed inclusive end line number in the post-diff file.
    pub end_line: usize,
    /// Finding severity.
    pub severity: FindingSeverity,
    /// Finding category.
    pub category: ReviewCategory,
    /// Actionable explanation of the defect.
    pub message: String,
    /// Optional replacement code block for `--fix` auto-remediation.
    pub suggested_replacement: Option<String>,
}

impl ReviewFinding {
    /// Formats the canonical `file:line` or `file:start-end` anchor string (`L78.E.1`).
    #[must_use]
    pub fn file_line_anchor(&self) -> String {
        if self.start_line == self.end_line {
            format!("{}:{}", self.file, self.start_line)
        } else {
            format!("{}:{}-{}", self.file, self.start_line, self.end_line)
        }
    }
}
/// Receipt for a single `--fix` hunk applied to a workspace file (`L78.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedReviewFix {
    /// Target file path.
    pub file: String,
    /// 1-indexed start line replaced.
    pub start_line: usize,
    /// 1-indexed end line replaced.
    pub end_line: usize,
    /// Replacement code applied.
    pub replacement: String,
}
/// Combined static + model-driven `/review` report (`L78.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDrivenReviewReport {
    /// Reviewed scope (`Staged`, `Unstaged`, `Branch`, `Commit`).
    pub scope: ReviewScope,
    /// Whether `--fix` auto-remediation was enabled.
    pub fix_requested: bool,
    /// Whether `--ultra` mode was enabled.
    pub ultra_mode: bool,
    /// Tier-1 zero-latency static hygiene summary from [`analyze_review_diff`].
    pub static_hygiene_summary: String,
    /// Rendered `prompts/tasks/review_feedback.tmpl.md` prompt sent to the model.
    pub prompt_rendered: String,
    /// Structured findings with `file:line` anchors.
    pub findings: Vec<ReviewFinding>,
    /// Fixes automatically applied when `fix_requested` is `true`.
    pub applied_fixes: Vec<AppliedReviewFix>,
}
/// Vulnerability class audited by `/security-review` (`L78.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecurityVulnerabilityClass {
    /// Unsound `unsafe` block or broken memory/pointer invariant.
    UnsafeInvariant,
    /// Shell/OS command injection.
    CommandInjection,
    /// SQL query injection.
    SqlInjection,
    /// Prompt or template delimiter injection.
    TemplatePromptInjection,
    /// Unsanitized `../` or symlink path traversal.
    PathTraversal,
    /// Unchecked arithmetic overflow/underflow on untrusted lengths.
    IntegerOverflow,
    /// Hardcoded API key, private key, token, or secret exposure.
    CredentialExposure,
}
/// Structured line-anchored security finding emitted by `/security-review` (`L78.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityFinding {
    /// Relative workspace file path.
    pub file: String,
    /// 1-indexed start line in the post-diff file.
    pub start_line: usize,
    /// 1-indexed inclusive end line in the post-diff file.
    pub end_line: usize,
    /// Severity level.
    pub severity: FindingSeverity,
    /// Vulnerability class.
    pub vulnerability_class: SecurityVulnerabilityClass,
    /// Explanation of the exploit vector and impact.
    pub description: String,
    /// Concrete remediation snippet or guidance.
    pub remediation: Option<String>,
}

impl SecurityFinding {
    /// Formats the canonical `file:line` or `file:start-end` anchor string (`L78.E.1`).
    #[must_use]
    pub fn file_line_anchor(&self) -> String {
        if self.start_line == self.end_line {
            format!("{}:{}", self.file, self.start_line)
        } else {
            format!("{}:{}-{}", self.file, self.start_line, self.end_line)
        }
    }
}
/// Structured audit report returned by `/security-review [base_ref]` (`L78.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityReviewReport {
    /// Base reference compared against (`HEAD`, branch name, or commit SHA).
    pub base_ref: String,
    /// Rendered `prompts/commands/security_review.tmpl.md` prompt.
    pub prompt_rendered: String,
    /// Discovered security findings with `file:line` anchors.
    pub findings: Vec<SecurityFinding>,
}
/// Extracts line-anchored `(file, line_number, added_line_text)` triples from a unified diff.
#[must_use]
pub fn extract_added_diff_lines(diff_str: &str) -> Vec<(String, usize, String)> {
    let mut current_file = String::new();
    let mut current_line_num = 0_usize;
    let mut out = Vec::new();
    for line in diff_str.lines() {
        if let Some(stripped) = line.strip_prefix("+++ b/") {
            stripped.clone_into(&mut current_file);
        } else if line.starts_with("--- ") {
            // ignore old file header
        } else if let Some(hunk_header) = line.strip_prefix("@@ ") {
            if let Some(idx) = hunk_header.find(" @@") {
                let ranges = &hunk_header[..idx];
                if let Some(second_part) = ranges.split_whitespace().nth(1) {
                    let start = second_part.strip_prefix('+').unwrap_or(second_part);
                    let first_part = start.split(',').next().unwrap_or("0");
                    current_line_num = first_part.parse::<usize>().unwrap_or_else(|err| {
                        tracing::debug!(hunk_start = first_part, error = %err, "invalid diff hunk line number; defaulting to 0");
                        0
                    });
                }
            }
        } else if let Some(added) = line.strip_prefix('+') {
            if !line.starts_with("+++") && !current_file.is_empty() {
                out.push((current_file.clone(), current_line_num, added.to_owned()));
                current_line_num = current_line_num.saturating_add(1);
            }
        } else if line.starts_with('-') && !line.starts_with("---") {
            // deleted line does not advance new-file line counter
        } else if !line.starts_with('\\') && !line.starts_with("diff") && !line.starts_with("index")
        {
            current_line_num = current_line_num.saturating_add(1);
        }
    }
    out
}

mod review_tail;
pub use review_tail::{
    apply_review_fixes_in_memory, apply_review_fixes_to_disk, run_model_driven_review,
    run_security_review,
};
