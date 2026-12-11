use std::path::{Path, PathBuf};

use flm_chat::review::{ReviewFeedback, ReviewVerdict};
use flm_vcs::{FileDiffEntry, JjWorkspaceEngine};

const VIRTUAL_WORKSPACE_ROOT: &str = "/workspace";
const MSG_LISTING_CHANGES: &str = "listing changes...";
const MSG_NO_CHANGES: &str = "  no recent changes in workspace";
const VERDICT_APPROVE: &str = "approve";
const VERDICT_REQUEST_CHANGES: &str = "request_changes";
const VERDICT_COMMENT_ONLY: &str = "comment_only";

#[derive(Debug, serde::Serialize)]
struct ReviewChangeEntryJson<'a> {
    commit_id: &'a str,
    change_id: &'a str,
    description: &'a str,
    files: Vec<FileDiffEntry>,
}

#[derive(Debug, serde::Serialize)]
struct ReviewChangesReportJson<'a> {
    workdir: &'a Path,
    changes: &'a [ReviewChangeEntryJson<'a>],
}

#[derive(Debug, serde::Serialize)]
struct ReviewTurnDiffReportJson<'a> {
    turn_id: &'a str,
    commit_id: &'a str,
    change_id: &'a str,
    files: &'a [FileDiffEntry],
    unified_diff: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct ReviewRevertReportJson<'a> {
    turn_id: &'a str,
    commit_id: &'a str,
    reverted_count: usize,
    reverted_files: &'a [String],
}

#[derive(Debug, serde::Serialize)]
struct ReviewFeedbackReportJson<'a> {
    turn_id: &'a str,
    verdict: &'a str,
    summary: &'a str,
}

fn resolve_workdir(override_dir: Option<&Path>) -> Result<PathBuf, flm_common::Error> {
    match override_dir {
        Some(dir) => Ok(dir.to_path_buf()),
        None => std::env::current_dir().map_err(|e| {
            flm_common::Error::Config(format!("failed to determine current directory: {e}"))
        }),
    }
}

fn open_engine(workdir: &Path) -> Result<JjWorkspaceEngine, flm_common::Error> {
    let host_str = workdir.to_string_lossy();
    JjWorkspaceEngine::new_native_colocated(&host_str, VIRTUAL_WORKSPACE_ROOT)
        .map_err(|e| flm_common::Error::Config(format!("failed opening JjWorkspaceEngine: {e}")))
}

/// Lists recent `FileChangeSet` / commits from `JjWorkspaceEngine` in the given directory.
///
/// # Errors
/// Returns `flm_common::Error` if the workspace VCS cannot be opened or queried.
pub fn run_changes_in_dir(workdir: &Path) -> flm_common::Result<()> {
    let state_file = workdir.join(flm_vcs::STATE_FILE_SUBPATH);
    if !state_file.exists() {
        if crate::output::is_json() {
            crate::out_json!(&ReviewChangesReportJson {
                workdir,
                changes: &[],
            });
        } else {
            crate::out_println!("{MSG_LISTING_CHANGES}");
            crate::out_println!("{MSG_NO_CHANGES}");
        }
        return Ok(());
    }

    let engine = open_engine(workdir)?;
    let commits = engine.recent_commits();
    if crate::output::is_json() {
        let mut json_commits = Vec::new();
        for commit in &commits {
            if commit.parents.is_empty() {
                continue;
            }
            let diff_entries = match engine.get_diff_for_commit(&commit.commit_id) {
                Ok(entries) => entries,
                Err(err) => {
                    tracing::warn!(
                        "failed getting diff for commit {}: {err}",
                        commit.commit_id.as_str()
                    );
                    Vec::new()
                }
            };
            json_commits.push(ReviewChangeEntryJson {
                commit_id: commit.commit_id.as_str(),
                change_id: commit.change_id.as_str(),
                description: &commit.description,
                files: diff_entries,
            });
        }
        crate::out_json!(&ReviewChangesReportJson {
            workdir,
            changes: &json_commits,
        });
        return Ok(());
    }

    crate::out_println!("{MSG_LISTING_CHANGES}");
    let mut changes_found = false;

    for commit in &commits {
        if commit.parents.is_empty() {
            continue;
        }
        changes_found = true;
        let diff_entries = match engine.get_diff_for_commit(&commit.commit_id) {
            Ok(entries) => entries,
            Err(err) => {
                tracing::warn!(
                    "failed getting diff for commit {}: {err}",
                    commit.commit_id.as_str()
                );
                Vec::new()
            }
        };
        crate::out_println!(
            "commit {} ({}) — {}",
            commit.commit_id.as_str(),
            commit.change_id.as_str(),
            commit.description
        );
        for file in diff_entries {
            crate::out_println!(
                "  [{:?}] {} (+{} -{})",
                file.status,
                file.path,
                file.lines_added,
                file.lines_removed
            );
        }
    }

    if !changes_found {
        crate::out_println!("{MSG_NO_CHANGES}");
    }
    Ok(())
}

/// Lists recent `FileChangeSet` entries for the active workspace.
///
/// # Errors
/// Returns `flm_common::Error` if the workspace change log cannot be read.
pub fn run_changes() -> flm_common::Result<()> {
    let workdir = resolve_workdir(None)?;
    run_changes_in_dir(&workdir)
}

/// Retrieves and prints unified diff for `<turn_id>` from `JjWorkspaceEngine` in the given directory.
///
/// # Errors
/// Returns `flm_common::Error` if the turn cannot be found or the diff cannot be computed.
pub fn run_diff_in_dir(turn_id: &str, workdir: &Path) -> flm_common::Result<String> {
    let engine = open_engine(workdir)?;
    let commit = engine.find_commit(turn_id).ok_or_else(|| {
        flm_common::Error::Config(format!(
            "turn or commit '{turn_id}' not found in workspace VCS"
        ))
    })?;

    let diff_entries = engine
        .get_diff_for_commit(&commit.commit_id)
        .map_err(|e| flm_common::Error::Config(format!("failed computing turn diff: {e}")))?;

    let mut full_diff = String::new();
    for entry in &diff_entries {
        if !full_diff.is_empty() {
            full_diff.push('\n');
        }
        full_diff.push_str(&entry.unified_diff);
    }

    if crate::output::is_json() {
        crate::out_json!(&ReviewTurnDiffReportJson {
            turn_id,
            commit_id: commit.commit_id.as_str(),
            change_id: commit.change_id.as_str(),
            files: &diff_entries,
            unified_diff: &full_diff,
        });
    } else if full_diff.trim().is_empty() {
        crate::out_println!("no changes in {turn_id}");
    } else {
        crate::out_println!("{full_diff}");
    }

    Ok(full_diff)
}

/// Prints unified diff for `<turn_id>`.
///
/// # Errors
/// Returns `flm_common::Error` if the turn diff cannot be retrieved.
pub fn run_diff(turn_id: &str) -> flm_common::Result<()> {
    let workdir = resolve_workdir(None)?;
    let full_diff = run_diff_in_dir(turn_id, &workdir)?;
    tracing::debug!(turn_id, len = full_diff.len(), "printed turn diff");
    Ok(())
}

/// Reverts changes from `<turn_id>` restoring mutated workspace files in the given directory.
///
/// # Errors
/// Returns `flm_common::Error` if the revert operation fails.
pub fn run_revert_in_dir(
    turn_id: &str,
    file: Option<&Path>,
    workdir: &Path,
) -> flm_common::Result<Vec<String>> {
    let mut engine = open_engine(workdir)?;
    let commit = engine
        .find_commit(turn_id)
        .ok_or_else(|| {
            flm_common::Error::Config(format!(
                "turn or commit '{turn_id}' not found in workspace VCS"
            ))
        })?
        .clone();

    let file_filter_str = file.map(|p| p.to_string_lossy());
    let restored = engine
        .revert_commit(&commit.commit_id, file_filter_str.as_deref())
        .map_err(|e| flm_common::Error::Config(format!("failed reverting turn {turn_id}: {e}")))?;

    if crate::output::is_json() {
        crate::out_json!(&ReviewRevertReportJson {
            turn_id,
            commit_id: commit.commit_id.as_str(),
            reverted_count: restored.len(),
            reverted_files: &restored,
        });
    } else {
        crate::out_println!(
            "reverted {} file(s) for turn {turn_id}: {:?}",
            restored.len(),
            restored
        );
    }
    Ok(restored)
}

/// Reverts changes from `<turn_id>`.
///
/// # Errors
/// Returns `flm_common::Error` if the turn changes cannot be reverted.
pub fn run_revert(turn_id: &str, file: Option<&Path>) -> flm_common::Result<()> {
    let workdir = resolve_workdir(None)?;
    let restored = run_revert_in_dir(turn_id, file, &workdir)?;
    tracing::debug!(turn_id, count = restored.len(), "reverted turn changes");
    Ok(())
}

/// Records structured `ReviewFeedback` into the workspace review metadata in the given directory.
///
/// # Errors
/// Returns `flm_common::Error` if the review verdict is invalid or feedback cannot be persisted.
pub fn run_review_in_dir(
    turn_id: &str,
    verdict: Option<&str>,
    comment: Option<&str>,
    workdir: &Path,
) -> flm_common::Result<()> {
    let mut engine = open_engine(workdir)?;
    let structured_verdict = match verdict.unwrap_or(VERDICT_COMMENT_ONLY) {
        VERDICT_APPROVE => ReviewVerdict::Approve,
        VERDICT_REQUEST_CHANGES => ReviewVerdict::RequestChanges,
        VERDICT_COMMENT_ONLY => ReviewVerdict::CommentOnly,
        other => {
            return Err(flm_common::Error::Config(format!(
                "invalid review verdict '{other}'; expected one of: '{VERDICT_APPROVE}', '{VERDICT_REQUEST_CHANGES}', '{VERDICT_COMMENT_ONLY}'"
            )));
        }
    };

    let feedback = ReviewFeedback {
        verdict: structured_verdict,
        summary: comment.unwrap_or("").to_owned(),
        comments: Vec::new(),
    };

    engine
        .record_review(turn_id, Some(feedback.verdict.as_str()), comment)
        .map_err(|e| flm_common::Error::Config(format!("failed recording review: {e}")))?;

    if crate::output::is_json() {
        crate::out_json!(&ReviewFeedbackReportJson {
            turn_id,
            verdict: feedback.verdict.as_str(),
            summary: &feedback.summary,
        });
    } else {
        crate::out_println!(
            "recorded review for {turn_id}: verdict={:?}, summary={:?}",
            feedback.verdict.as_str(),
            feedback.summary
        );
    }
    Ok(())
}

/// Records a structured `ReviewFeedback`.
///
/// # Errors
/// Returns `flm_common::Error` if the review feedback cannot be persisted.
pub fn run_review(
    turn_id: &str,
    verdict: Option<&str>,
    comment: Option<&str>,
) -> flm_common::Result<()> {
    let workdir = resolve_workdir(None)?;
    run_review_in_dir(turn_id, verdict, comment, &workdir)
}
