//! Automatic crash-truncation self-healing (`heal_corrupt_vcs_state`) for colocated
//! `.git` loose objects, packfiles, NUL-corrupted reflogs, and `.jj/vcs_state.json`.

use std::{
    collections::HashSet,
    fs,
    path::{Component, Path},
};

use serde::{
    Deserialize, Serialize,
    de::{Deserializer, IgnoredAny, MapAccess, Visitor},
};

use crate::{
    JjTreeSyncError,
    atomic_io::write_file_atomic_synced,
    git_objects::{
        SHA1_HEX_LEN, ZERO_SHA1_HEX, is_valid_sha1_hex, read_git_branch_commit_hex,
        read_git_head_branch, read_git_loose_object, split_sha1_fanout,
    },
    lock::reap_orphan_vcs_locks,
};

/// Summary of repairs performed by [`heal_corrupt_vcs_state`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealReport {
    /// Number of orphan `.git/*.lock` and `.jj/**/*.lock` files removed.
    pub reaped_locks: usize,
    /// Number of truncated (`< 8` bytes) or corrupt loose objects pruned under `.git/objects/??/*`.
    pub pruned_loose_objects: usize,
    /// Number of `0`-byte `.pack` or `.idx` files removed under `.git/objects/pack/`.
    pub pruned_pack_files: usize,
    /// Number of reflog files sanitized to strip NUL bytes or malformed lines.
    pub sanitized_reflogs: usize,
    /// Broken branch tip commit SHA-1 before healing, if rewound.
    pub rewound_from_commit: Option<String>,
    /// Intact ancestor commit SHA-1 restored from reflogs, if rewound.
    pub restored_to_commit: Option<String>,
    /// Whether `.jj/vcs_state.json` was restored from `.jj/vcs_state.json.bak`.
    pub restored_jj_state_from_backup: bool,
}

impl HealReport {
    /// Returns `true` if any repair action was taken.
    #[must_use]
    pub const fn any_healed(&self) -> bool {
        self.reaped_locks > 0
            || self.pruned_loose_objects > 0
            || self.pruned_pack_files > 0
            || self.sanitized_reflogs > 0
            || self.rewound_from_commit.is_some()
            || self.restored_jj_state_from_backup
    }
}

const MIN_NONEMPTY_PACK_BYTES: u64 = 12;

pub(crate) fn is_non_symlink_dir(path: &Path) -> bool {
    match fs::symlink_metadata(path) {
        Ok(meta) => !meta.file_type().is_symlink() && meta.is_dir(),
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "directory symlink_metadata check skipped");
            false
        }
    }
}

pub(crate) fn is_non_symlink_file(path: &Path) -> bool {
    match fs::symlink_metadata(path) {
        Ok(meta) => !meta.file_type().is_symlink() && meta.is_file(),
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "file symlink_metadata check skipped");
            false
        }
    }
}

pub(crate) fn is_symlink_path(path: &Path) -> bool {
    match fs::symlink_metadata(path) {
        Ok(meta) => meta.file_type().is_symlink(),
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "symlink probe absent");
            false
        }
    }
}

/// Verifies that `workspace_root` is a non-symlink directory and that every existing path component
/// from `workspace_root` down to `target` (inclusive) is free of symlinks, with intermediate
/// existing components confirmed to be directories.
pub(crate) fn verify_no_symlink_components(
    workspace_root: &Path,
    target: &Path,
) -> Result<(), JjTreeSyncError> {
    let root_meta =
        fs::symlink_metadata(workspace_root).map_err(|err| JjTreeSyncError::IoError {
            path: workspace_root.display().to_string(),
            detail: err.to_string(),
        })?;
    if root_meta.file_type().is_symlink() || !root_meta.is_dir() {
        return Err(JjTreeSyncError::IoError {
            path: workspace_root.display().to_string(),
            detail: "workspace_root must be a non-symlink directory".to_owned(),
        });
    }
    if target == workspace_root {
        return Ok(());
    }
    let rel = target
        .strip_prefix(workspace_root)
        .map_err(|err| JjTreeSyncError::IoError {
            path: target.display().to_string(),
            detail: format!("target escapes workspace_root: {err}"),
        })?;
    let comps: Vec<Component<'_>> = rel.components().collect();
    for comp in &comps {
        if !matches!(comp, Component::Normal(_)) {
            return Err(JjTreeSyncError::IoError {
                path: target.display().to_string(),
                detail: "unsafe non-normal path component in VCS target".to_owned(),
            });
        }
    }
    let mut cur = workspace_root.to_path_buf();
    for (idx, comp) in comps.iter().enumerate() {
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(JjTreeSyncError::IoError {
                    path: cur.display().to_string(),
                    detail: "refusing to traverse or modify symlink component".to_owned(),
                });
            }
            Ok(meta) if idx + 1 < comps.len() && !meta.is_dir() => {
                return Err(JjTreeSyncError::IoError {
                    path: cur.display().to_string(),
                    detail: "intermediate VCS path component is not a directory".to_owned(),
                });
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(JjTreeSyncError::IoError {
                    path: cur.display().to_string(),
                    detail: err.to_string(),
                });
            }
        }
    }
    Ok(())
}

pub(crate) fn has_nonempty_git_packfiles(git_dir: &Path) -> bool {
    if !is_non_symlink_dir(&git_dir.join("objects")) {
        return false;
    }
    let pack_dir = git_dir.join("objects/pack");
    if !is_non_symlink_dir(&pack_dir) {
        return false;
    }
    let Ok(entries) = fs::read_dir(&pack_dir) else {
        return false;
    };
    let mut has_pack = false;
    let mut has_idx = false;
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() || meta.len() < MIN_NONEMPTY_PACK_BYTES
        {
            continue;
        }
        match path.extension().and_then(|e| e.to_str()) {
            Some("pack") => has_pack = true,
            Some("idx") => has_idx = true,
            _ => {}
        }
    }
    has_pack && has_idx
}

pub(crate) fn is_packed_object_candidate(
    git_dir: &Path,
    sha1_hex: &str,
    pruned_shas: &HashSet<String>,
) -> bool {
    if !is_valid_sha1_hex(sha1_hex) || pruned_shas.contains(&sha1_hex.to_ascii_lowercase()) {
        return false;
    }
    let (fanout, rest) = split_sha1_fanout(sha1_hex);
    let loose_path = git_dir.join("objects").join(fanout).join(rest);
    match fs::symlink_metadata(&loose_path) {
        Ok(_) => false,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            has_nonempty_git_packfiles(git_dir)
        }
        Err(err) => {
            tracing::trace!(error = %err, path = %loose_path.display(), "loose object metadata check failed");
            false
        }
    }
}

pub(crate) fn is_packed_commit_candidate(
    git_dir: &Path,
    commit_hex: &str,
    pruned_shas: &HashSet<String>,
) -> bool {
    is_packed_object_candidate(git_dir, commit_hex, pruned_shas)
}

/// Verifies that `commit_hex`, its root tree, and all referenced loose subtrees/blobs are intact.
///
/// Treats absent (`NotFound`) child trees and blobs as packed when non-empty Git packfiles exist.
#[must_use]
pub fn is_git_commit_deeply_intact(git_dir: &Path, commit_hex: &str) -> bool {
    let empty_pruned = HashSet::new();
    is_git_commit_deeply_intact_excluding_pruned(git_dir, commit_hex, &empty_pruned)
}

pub(crate) fn is_git_commit_deeply_intact_excluding_pruned(
    git_dir: &Path,
    commit_hex: &str,
    pruned_shas: &HashSet<String>,
) -> bool {
    if pruned_shas.contains(&commit_hex.to_ascii_lowercase()) {
        return false;
    }
    let Ok((obj_type, payload)) = read_git_loose_object(git_dir, commit_hex) else {
        return false;
    };
    if obj_type != "commit" {
        return false;
    }
    let Ok(commit_text) = std::str::from_utf8(&payload) else {
        return false;
    };
    let Some(tree_hex) = commit_text
        .lines()
        .find_map(|line| line.strip_prefix("tree ").map(str::trim))
    else {
        return false;
    };
    let mut verified_trees = HashSet::new();
    let mut active_ancestors = HashSet::new();
    is_git_tree_deeply_intact(
        git_dir,
        tree_hex,
        0,
        (&mut verified_trees, &mut active_ancestors),
        pruned_shas,
    )
}

fn is_git_tree_deeply_intact(
    git_dir: &Path,
    tree_hex: &str,
    depth: usize,
    (verified, ancestors): (&mut HashSet<String>, &mut HashSet<String>),
    pruned_shas: &HashSet<String>,
) -> bool {
    if depth > crate::git_objects::MAX_GIT_TREE_DEPTH {
        return false;
    }
    let lower_hex = tree_hex.to_ascii_lowercase();
    if !is_valid_sha1_hex(tree_hex) || pruned_shas.contains(&lower_hex) {
        return false;
    }
    if verified.contains(&lower_hex) {
        return true;
    }
    if !ancestors.insert(lower_hex.clone()) {
        return false;
    }
    let payload = match read_git_loose_object(git_dir, tree_hex) {
        Ok((obj_type, payload)) => {
            if obj_type != "tree" {
                let _removed = ancestors.remove(&lower_hex);
                return false;
            }
            payload
        }
        Err(err) => {
            tracing::trace!(error = %err, tree_hex, "loose tree not readable; checking packfile candidacy");
            let _removed = ancestors.remove(&lower_hex);
            let packed_ok = is_packed_object_candidate(git_dir, tree_hex, pruned_shas);
            if packed_ok {
                let _inserted = verified.insert(lower_hex);
            }
            return packed_ok;
        }
    };
    let mut cursor = 0usize;
    while cursor < payload.len() {
        let tail = payload.get(cursor..).unwrap_or(&[]);
        let Some(nul_offset) = tail.iter().position(|&b| b == 0) else {
            let _removed = ancestors.remove(&lower_hex);
            return false;
        };
        let header_bytes = tail.get(..nul_offset).unwrap_or(&[]);
        let Ok(header_str) = std::str::from_utf8(header_bytes) else {
            let _removed = ancestors.remove(&lower_hex);
            return false;
        };
        let mode = header_str.split_once(' ').map_or("", |(m, _)| m);
        let Some(sha_start) = cursor
            .checked_add(nul_offset)
            .and_then(|v| v.checked_add(1))
        else {
            let _removed = ancestors.remove(&lower_hex);
            return false;
        };
        let Some(sha_end) = sha_start.checked_add(20) else {
            let _removed = ancestors.remove(&lower_hex);
            return false;
        };
        let Some(sha_bytes) = payload.get(sha_start..sha_end) else {
            let _removed = ancestors.remove(&lower_hex);
            return false;
        };
        let child_hex = hex::encode(sha_bytes);
        cursor = sha_end;

        if mode == "40000" || mode == "040000" {
            if !is_git_tree_deeply_intact(
                git_dir,
                &child_hex,
                depth + 1,
                (verified, ancestors),
                pruned_shas,
            ) {
                let _removed = ancestors.remove(&lower_hex);
                return false;
            }
        } else if mode != "160000" {
            match read_git_loose_object(git_dir, &child_hex) {
                Ok((blob_type, _)) => {
                    if blob_type != "blob" {
                        let _removed = ancestors.remove(&lower_hex);
                        return false;
                    }
                }
                Err(err) => {
                    tracing::trace!(error = %err, child_hex, "loose blob not readable; checking packfile candidacy");
                    if !is_packed_object_candidate(git_dir, &child_hex, pruned_shas) {
                        let _removed = ancestors.remove(&lower_hex);
                        return false;
                    }
                }
            }
        }
    }
    let _removed = ancestors.remove(&lower_hex);
    let _inserted = verified.insert(lower_hex);
    true
}

/// Automatically repairs a colocated `.jj`/`.git` workspace after a host crash or power loss:
/// 1. Reaps stale `.lock` files.
/// 2. Prunes truncated (`< 8` bytes) or corrupt loose objects and `0`-byte packfiles.
/// 3. Strips NUL bytes from `.git/logs/HEAD` and `.git/logs/refs/heads/*`.
/// 4. Rewinds a crash-truncated branch ref to the newest deeply-intact commit in the reflog.
/// 5. Restores a truncated `.jj/vcs_state.json` from `.jj/vcs_state.json.bak` if available.
///
/// # Errors
///
/// Returns [`JjTreeSyncError`] if atomic ref restoration fails.
pub fn heal_corrupt_vcs_state(workspace_root: &Path) -> Result<HealReport, JjTreeSyncError> {
    if !is_non_symlink_dir(workspace_root) {
        return Ok(HealReport::default());
    }
    let mut report = HealReport {
        reaped_locks: reap_orphan_vcs_locks(workspace_root),
        ..HealReport::default()
    };

    let git_dir = workspace_root.join(".git");
    if is_non_symlink_dir(&git_dir) {
        let (pruned_loose, pruned_shas) = prune_corrupt_git_loose_objects(workspace_root, &git_dir);
        report.pruned_loose_objects = pruned_loose;
        report.pruned_pack_files = prune_empty_git_pack_files(workspace_root, &git_dir);

        let branch = read_git_head_branch(workspace_root);
        let ref_path = git_dir.join("refs/heads").join(&branch);
        let ref_components_safe = match verify_no_symlink_components(workspace_root, &ref_path) {
            Ok(()) => true,
            Err(err) => {
                tracing::warn!(error = %err, branch = %branch, "Skipping symlinked branch ref during heal");
                false
            }
        };
        if ref_components_safe
            && let Some(current_hex) = read_git_branch_commit_hex(workspace_root, &branch)
            && !is_git_commit_deeply_intact_excluding_pruned(&git_dir, &current_hex, &pruned_shas)
            && !is_packed_commit_candidate(&git_dir, &current_hex, &pruned_shas)
        {
            report.rewound_from_commit = Some(current_hex.clone());
            let candidates =
                collect_reflog_candidates(workspace_root, &git_dir, &branch, &current_hex);
            let mut restored = None;
            for cand in candidates {
                if is_git_commit_deeply_intact_excluding_pruned(&git_dir, &cand, &pruned_shas)
                    || is_packed_commit_candidate(&git_dir, &cand, &pruned_shas)
                {
                    restored = Some(cand);
                    break;
                }
            }
            if let Some(intact_hex) = restored {
                verify_no_symlink_components(workspace_root, &ref_path)?;
                write_file_atomic_synced(&ref_path, format!("{intact_hex}\n").as_bytes())?;
                report.restored_to_commit = Some(intact_hex);
            } else if is_non_symlink_file(&ref_path)
                && remove_writable_file(workspace_root, &ref_path)
            {
                tracing::warn!(branch = %branch, "Removed unrecoverable corrupt branch ref");
            }
        }

        report.sanitized_reflogs = sanitize_git_reflogs(workspace_root, &git_dir, &pruned_shas);
    }

    report.restored_jj_state_from_backup = heal_jj_vcs_state_json(workspace_root)?;
    Ok(report)
}

fn remove_writable_file(workspace_root: &Path, path: &Path) -> bool {
    if let Err(err) = verify_no_symlink_components(workspace_root, path) {
        tracing::warn!(error = %err, path = %path.display(), "Refusing to prune file through symlink component");
        return false;
    }
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "symlink_metadata before remove_file skipped");
            return false;
        }
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        tracing::warn!(
            path = %path.display(),
            "Refusing to chmod or prune symlink or non-regular file"
        );
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mut perms = meta.permissions();
        perms.set_mode(0o644);
        if let Err(err) = fs::set_permissions(path, perms) {
            tracing::trace!(error = %err, "chmod before remove_file skipped");
        }
    }
    match fs::remove_file(path) {
        Ok(()) => true,
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "remove_writable_file failed");
            false
        }
    }
}

fn prune_corrupt_git_loose_objects(
    workspace_root: &Path,
    git_dir: &Path,
) -> (usize, HashSet<String>) {
    let mut pruned_shas = HashSet::new();
    let objects_dir = git_dir.join("objects");
    if !is_non_symlink_dir(&objects_dir) {
        return (0, pruned_shas);
    }
    let Ok(fanout_dirs) = fs::read_dir(&objects_dir) else {
        return (0, pruned_shas);
    };
    let mut pruned = 0usize;
    for dir_res in fanout_dirs {
        let Ok(dir_entry) = dir_res else {
            continue;
        };
        let Ok(dir_ft) = dir_entry.file_type() else {
            continue;
        };
        if dir_ft.is_symlink() || !dir_ft.is_dir() {
            continue;
        }
        let fanout_name = dir_entry.file_name();
        let fanout_str = fanout_name.to_string_lossy();
        if fanout_str.len() != 2 || !fanout_str.chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        let Ok(files) = fs::read_dir(dir_entry.path()) else {
            continue;
        };
        for file_res in files {
            let Ok(file_entry) = file_res else {
                continue;
            };
            let Ok(file_ft) = file_entry.file_type() else {
                continue;
            };
            if file_ft.is_symlink() || !file_ft.is_file() {
                continue;
            }
            let file_name = file_entry.file_name();
            let file_str = file_name.to_string_lossy();
            if file_str.starts_with('.') {
                if remove_writable_file(workspace_root, &file_entry.path()) {
                    pruned += 1;
                }
                continue;
            }
            if file_str.len() != SHA1_HEX_LEN - 2
                || !file_str.chars().all(|c| c.is_ascii_hexdigit())
            {
                continue;
            }
            let full_hex = format!("{fanout_str}{file_str}").to_ascii_lowercase();
            match read_git_loose_object(git_dir, &full_hex) {
                Ok(_) => {}
                Err(err) => {
                    if remove_writable_file(workspace_root, &file_entry.path()) {
                        tracing::warn!(
                            object = %full_hex,
                            error = %err,
                            "Pruned corrupt/truncated Git loose object"
                        );
                        pruned += 1;
                        pruned_shas.insert(full_hex);
                    }
                }
            }
        }
    }
    (pruned, pruned_shas)
}

fn prune_empty_git_pack_files(workspace_root: &Path, git_dir: &Path) -> usize {
    if !is_non_symlink_dir(&git_dir.join("objects")) {
        return 0;
    }
    let pack_dir = git_dir.join("objects/pack");
    if !is_non_symlink_dir(&pack_dir) {
        return 0;
    }
    let Ok(entries) = fs::read_dir(&pack_dir) else {
        return 0;
    };
    let mut pruned = 0usize;
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        let is_empty = match fs::symlink_metadata(&path) {
            Ok(meta) => !meta.file_type().is_symlink() && meta.is_file() && meta.len() == 0,
            Err(err) => {
                tracing::trace!(error = %err, path = %path.display(), "packfile symlink_metadata skipped");
                false
            }
        };
        if is_empty && remove_writable_file(workspace_root, &path) {
            pruned += 1;
        }
    }
    pruned
}

fn sanitize_git_reflogs(
    workspace_root: &Path,
    git_dir: &Path,
    pruned_shas: &HashSet<String>,
) -> usize {
    let logs_dir = git_dir.join("logs");
    if !is_non_symlink_dir(&logs_dir) {
        return 0;
    }
    let mut sanitized = 0usize;
    let head_log = logs_dir.join("HEAD");
    if is_non_symlink_file(&head_log)
        && sanitize_single_reflog_file(workspace_root, git_dir, &head_log, pruned_shas)
    {
        sanitized += 1;
    }
    let logs_refs_dir = logs_dir.join("refs");
    let heads_log_dir = logs_refs_dir.join("heads");
    if !is_non_symlink_dir(&logs_refs_dir) || !is_non_symlink_dir(&heads_log_dir) {
        return sanitized;
    }
    sanitized +=
        sanitize_reflogs_in_dir_recursive(workspace_root, git_dir, &heads_log_dir, pruned_shas);
    sanitized
}

fn sanitize_reflogs_in_dir_recursive(
    workspace_root: &Path,
    git_dir: &Path,
    dir: &Path,
    pruned_shas: &HashSet<String>,
) -> usize {
    if let Err(err) = verify_no_symlink_components(workspace_root, dir) {
        tracing::trace!(error = %err, path = %dir.display(), "Skipping symlinked reflog dir");
        return 0;
    }
    if !is_non_symlink_dir(dir) {
        return 0;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut sanitized = 0usize;
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            sanitized +=
                sanitize_reflogs_in_dir_recursive(workspace_root, git_dir, &path, pruned_shas);
        } else if ft.is_file()
            && sanitize_single_reflog_file(workspace_root, git_dir, &path, pruned_shas)
        {
            sanitized += 1;
        }
    }
    sanitized
}

fn sanitize_single_reflog_file(
    workspace_root: &Path,
    git_dir: &Path,
    path: &Path,
    pruned_shas: &HashSet<String>,
) -> bool {
    if let Err(err) = verify_no_symlink_components(workspace_root, path) {
        tracing::warn!(error = %err, path = %path.display(), "Refusing to sanitize reflog through symlink");
        return false;
    }
    if !is_non_symlink_file(path) {
        return false;
    }
    let Ok(raw) = fs::read(path) else {
        return false;
    };
    let had_nul = raw.contains(&0);
    let cleaned_bytes: Vec<u8> = raw.into_iter().filter(|&b| b != 0).collect();
    let text = String::from_utf8_lossy(&cleaned_bytes);
    let mut valid_lines = Vec::new();
    let mut dropped_line = false;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let old_ok = parts.next().is_some_and(|s| {
            s == ZERO_SHA1_HEX
                || (is_valid_sha1_hex(s)
                    && (is_git_commit_deeply_intact_excluding_pruned(git_dir, s, pruned_shas)
                        || is_packed_commit_candidate(git_dir, s, pruned_shas)))
        });
        let new_ok = parts.next().is_some_and(|s| {
            is_valid_sha1_hex(s)
                && (is_git_commit_deeply_intact_excluding_pruned(git_dir, s, pruned_shas)
                    || is_packed_commit_candidate(git_dir, s, pruned_shas))
        });
        if old_ok && new_ok {
            valid_lines.push(line);
        } else {
            dropped_line = true;
        }
    }
    if !had_nul && !dropped_line {
        return false;
    }
    let mut new_content = valid_lines.join("\n");
    if !new_content.is_empty() {
        new_content.push('\n');
    }
    if let Err(err) = verify_no_symlink_components(workspace_root, path) {
        tracing::warn!(error = %err, path = %path.display(), "Refusing to write sanitized reflog through symlink");
        return false;
    }
    match write_file_atomic_synced(path, new_content.as_bytes()) {
        Ok(()) => true,
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "sanitize_single_reflog_file write failed");
            false
        }
    }
}

fn collect_reflog_candidates(
    workspace_root: &Path,
    git_dir: &Path,
    branch: &str,
    broken_hex: &str,
) -> Vec<String> {
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();
    seen.insert(broken_hex.to_ascii_lowercase());
    seen.insert(ZERO_SHA1_HEX.to_owned());

    for log_path in [
        git_dir.join("logs/refs/heads").join(branch),
        git_dir.join("logs/HEAD"),
    ] {
        if let Err(err) = verify_no_symlink_components(workspace_root, &log_path) {
            tracing::trace!(error = %err, path = %log_path.display(), "skipping symlinked reflog candidate path");
            continue;
        }
        if !is_non_symlink_file(&log_path) {
            continue;
        }
        let Ok(raw_bytes) = fs::read(&log_path) else {
            continue;
        };
        let clean_bytes: Vec<u8> = raw_bytes.into_iter().filter(|&b| b != 0).collect();
        let content = String::from_utf8_lossy(&clean_bytes);
        for line in content.lines().rev() {
            let mut parts = line.split_whitespace();
            let old_sha = parts.next();
            let new_sha = parts.next();
            for sha_opt in [new_sha, old_sha] {
                let Some(sha) = sha_opt else {
                    continue;
                };
                if is_valid_sha1_hex(sha) && seen.insert(sha.to_ascii_lowercase()) {
                    candidates.push(sha.to_ascii_lowercase());
                }
            }
        }
    }
    candidates
}

struct JsonObjectProbe;

impl<'de> Deserialize<'de> for JsonObjectProbe {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ObjectVisitor;

        impl<'de> Visitor<'de> for ObjectVisitor {
            type Value = JsonObjectProbe;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                while let Some((_key, _val)) = map.next_entry::<IgnoredAny, IgnoredAny>()? {}
                Ok(JsonObjectProbe)
            }
        }

        deserializer.deserialize_map(ObjectVisitor)
    }
}

fn is_valid_persisted_vcs_state_json(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    match serde_json::from_slice::<JsonObjectProbe>(bytes) {
        Ok(_) => true,
        Err(err) => {
            tracing::trace!(error = %err, "vcs_state.json failed structural JSON object parse");
            false
        }
    }
}

fn heal_jj_vcs_state_json(workspace_root: &Path) -> Result<bool, JjTreeSyncError> {
    let jj_dir = workspace_root.join(".jj");
    if !is_non_symlink_dir(&jj_dir) {
        return Ok(false);
    }
    let state_path = jj_dir.join("vcs_state.json");
    let bak_path = jj_dir.join("vcs_state.json.bak");
    if is_symlink_path(&state_path)
        || is_symlink_path(&bak_path)
        || match verify_no_symlink_components(workspace_root, &state_path) {
            Ok(()) => false,
            Err(err) => {
                tracing::warn!(error = %err, "Symlink component on .jj/vcs_state.json");
                true
            }
        }
        || match verify_no_symlink_components(workspace_root, &bak_path) {
            Ok(()) => false,
            Err(err) => {
                tracing::warn!(error = %err, "Symlink component on .jj/vcs_state.json.bak");
                true
            }
        }
    {
        tracing::warn!(
            dir = %jj_dir.display(),
            "Refusing to heal .jj/vcs_state.json when state or backup path is a symlink"
        );
        return Ok(false);
    }

    if !is_non_symlink_file(&state_path) {
        if is_non_symlink_file(&bak_path) {
            let bak_bytes = fs::read(&bak_path).map_err(|err| JjTreeSyncError::IoError {
                path: bak_path.display().to_string(),
                detail: err.to_string(),
            })?;
            if is_valid_persisted_vcs_state_json(&bak_bytes) {
                verify_no_symlink_components(workspace_root, &state_path)?;
                write_file_atomic_synced(&state_path, &bak_bytes)?;
                return Ok(true);
            }
        }
        return Ok(false);
    }

    let state_valid = match fs::read(&state_path) {
        Ok(bytes) => is_valid_persisted_vcs_state_json(&bytes),
        Err(err) => {
            tracing::trace!(error = %err, path = %state_path.display(), "vcs_state.json unreadable");
            false
        }
    };
    if state_valid {
        return Ok(false);
    }

    if is_non_symlink_file(&bak_path) {
        let bak_bytes = fs::read(&bak_path).map_err(|err| JjTreeSyncError::IoError {
            path: bak_path.display().to_string(),
            detail: err.to_string(),
        })?;
        if is_valid_persisted_vcs_state_json(&bak_bytes) {
            verify_no_symlink_components(workspace_root, &state_path)?;
            write_file_atomic_synced(&state_path, &bak_bytes)?;
            return Ok(true);
        }
    }
    Ok(false)
}
