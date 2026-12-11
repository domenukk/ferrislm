//! Crash-safe atomic `fdatasync` file writes (`write_file_atomic_synced`) and
//! accidental nested `.git` directory cleanup (`clean_nested_git_dirs`).

use std::{
    fs,
    io::Write as _,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use agent_vcs_core::IgnoreMatcher;

use crate::JjTreeSyncError;

/// Default directory names skipped at any depth during [`clean_nested_git_dirs`].
pub const DEFAULT_NESTED_GIT_SKIP_DIRS: &[&str] = &[".jj"];

static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Writes `content` to a sibling temporary file in `path`'s parent directory,
/// flushes and calls `sync_data()`, then atomically renames over `path`.
///
/// # Errors
///
/// Returns [`JjTreeSyncError`] if parent directory creation, temporary file write,
/// `sync_data()`, or atomic `rename` fails.
pub fn write_file_atomic_synced(path: &Path, content: &[u8]) -> Result<(), JjTreeSyncError> {
    let parent = path.parent().ok_or_else(|| JjTreeSyncError::IoError {
        path: path.display().to_string(),
        detail: "path has no parent directory".to_owned(),
    })?;
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent).map_err(|err| JjTreeSyncError::IoError {
            path: parent.display().to_string(),
            detail: err.to_string(),
        })?;
    }

    let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("atomic");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));

    if let Err(err) = write_and_sync_temp_file(&tmp_path, content) {
        if let Err(rm_err) = fs::remove_file(&tmp_path) {
            tracing::debug!(error = %rm_err, path = %tmp_path.display(), "Failed removing failed temp file");
        }
        return Err(err);
    }

    fs::rename(&tmp_path, path).map_err(|err| {
        if let Err(rm_err) = fs::remove_file(&tmp_path) {
            tracing::debug!(error = %rm_err, path = %tmp_path.display(), "Failed removing unrenamed temp file");
        }
        JjTreeSyncError::IoError {
            path: path.display().to_string(),
            detail: format!("atomic rename failed: {err}"),
        }
    })?;

    sync_parent_dir_best_effort(parent);
    Ok(())
}

fn write_and_sync_temp_file(tmp_path: &Path, content: &[u8]) -> Result<(), JjTreeSyncError> {
    let mut file = fs::File::create(tmp_path).map_err(|err| JjTreeSyncError::IoError {
        path: tmp_path.display().to_string(),
        detail: err.to_string(),
    })?;
    file.write_all(content)
        .map_err(|err| JjTreeSyncError::IoError {
            path: tmp_path.display().to_string(),
            detail: err.to_string(),
        })?;
    file.sync_data().map_err(|err| JjTreeSyncError::IoError {
        path: tmp_path.display().to_string(),
        detail: err.to_string(),
    })?;
    Ok(())
}

#[cfg(unix)]
fn sync_parent_dir_best_effort(parent: &Path) {
    if !parent.as_os_str().is_empty() {
        match fs::File::open(parent) {
            Ok(dir_file) => {
                if let Err(err) = dir_file.sync_data() {
                    tracing::trace!(error = %err, dir = %parent.display(), "Parent dir sync_data skipped");
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, dir = %parent.display(), "Parent dir open for sync skipped");
            }
        }
    }
}

#[cfg(not(unix))]
const fn sync_parent_dir_best_effort(_parent: &Path) {}

/// Recursively removes accidental nested `.git` directories inside subdirectories of `workspace_root`.
///
/// Respects workspace `.gitignore` / `.jjignore` rules and [`DEFAULT_NESTED_GIT_SKIP_DIRS`] without
/// touching `workspace_root/.git` or following symlinks, returning the count removed.
#[must_use]
pub fn clean_nested_git_dirs(workspace_root: &Path) -> usize {
    clean_nested_git_dirs_with_skip(workspace_root, DEFAULT_NESTED_GIT_SKIP_DIRS)
}

/// Recursively removes accidental nested `.git` directories inside `workspace_root`,
/// skipping any directory names listed in `skip_dir_names` or ignored by `.gitignore`/`.jjignore`.
#[must_use]
pub fn clean_nested_git_dirs_with_skip(workspace_root: &Path, skip_dir_names: &[&str]) -> usize {
    let mut matcher = IgnoreMatcher::new();
    for ignore_name in matcher.scoped_ignore_filenames().to_vec() {
        match fs::read_to_string(workspace_root.join(&ignore_name)) {
            Ok(content) => matcher.add_ignore_content("", &content),
            Err(err) => {
                tracing::trace!(error = %err, "Optional root ignore file not present");
            }
        }
    }
    clean_nested_git_dirs_inner(workspace_root, workspace_root, skip_dir_names, &matcher)
}

fn clean_nested_git_dirs_inner(
    root: &Path,
    dir: &Path,
    skip_dir_names: &[&str],
    matcher: &IgnoreMatcher,
) -> usize {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::trace!(error = %err, dir = %dir.display(), "Skipping unreadable directory in clean_nested_git_dirs");
            return 0;
        }
    };
    let is_root = dir == root;
    let mut removed = 0usize;
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if skip_dir_names.iter().any(|&skip| skip == name_str.as_ref()) {
            continue;
        }
        if name_str == ".git" {
            if !is_root && remove_nested_git_entry(&path, file_type.is_dir()) {
                removed += 1;
            }
            continue;
        }
        if file_type.is_dir() {
            let rel = path.strip_prefix(root).map_or_else(
                |_e| String::new(),
                |p| p.to_string_lossy().replace('\\', "/"),
            );
            if !rel.is_empty() && matcher.is_ignored(&rel, true) {
                continue;
            }
            removed += clean_nested_git_dirs_inner(root, &path, skip_dir_names, matcher);
        }
    }
    removed
}

fn remove_nested_git_entry(path: &Path, is_dir: bool) -> bool {
    let res = if is_dir {
        fs::remove_dir_all(path)
    } else {
        fs::remove_file(path)
    };
    match res {
        Ok(()) => {
            tracing::info!(path = %path.display(), "Removed accidental nested .git entry inside workspace");
            true
        }
        Err(err) => {
            tracing::warn!(error = %err, path = %path.display(), "Failed removing nested .git entry");
            false
        }
    }
}
