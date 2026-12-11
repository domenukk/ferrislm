//! Hierarchical `.git/info/exclude`, `.gitignore`, and `.jjignore` evaluation over any [`BoxVfs`]
//! (host OS, in-memory, browser OPFS, or iOS security-scoped container) for `rg` and `fd`.

use agent_vcs_core::IgnoreMatcher;

use crate::vfs::{BoxVfs, ROOT_SLASH};

/// Builds a root [`IgnoreMatcher`] loaded with `<root_dir>/.git/info/exclude` when present in `vfs`.
#[must_use]
pub(crate) fn load_root_vfs_ignore_matcher(vfs: &dyn BoxVfs, root_dir: &str) -> IgnoreMatcher {
    let mut matcher = IgnoreMatcher::new();
    let clean_root = root_dir.trim_end_matches('/');
    let exclude_paths: Vec<String> = matcher.root_exclude_paths().to_vec();
    for rel_exclude in exclude_paths {
        let full_exclude = if clean_root.is_empty() {
            format!("/{rel_exclude}")
        } else {
            format!("{clean_root}/{rel_exclude}")
        };
        if vfs.exists(&full_exclude) {
            match vfs.read_to_string(&full_exclude) {
                Ok(content) => matcher.add_ignore_content("", &content),
                Err(err) => {
                    tracing::trace!(
                        path = %full_exclude,
                        error = %err,
                        "flm-box vfs_ignore: failed reading root exclude file"
                    );
                }
            }
        }
    }
    matcher
}

/// Extends `parent` with `.gitignore` / `.jjignore` rules located directly in `current_dir`.
#[must_use]
pub(crate) fn extend_vfs_ignore_for_dir(
    parent: &IgnoreMatcher,
    vfs: &dyn BoxVfs,
    root_dir: &str,
    current_dir: &str,
) -> IgnoreMatcher {
    let dir_rel = vfs_rel_path(root_dir, current_dir);
    let clean_cur = current_dir.trim_end_matches('/');
    let mut local = parent.clone();
    for ignore_name in parent.scoped_ignore_filenames() {
        let ignore_path = if clean_cur.is_empty() {
            format!("/{ignore_name}")
        } else {
            format!("{clean_cur}/{ignore_name}")
        };
        if vfs.exists(&ignore_path) {
            match vfs.read_to_string(&ignore_path) {
                Ok(content) => local.add_ignore_content(dir_rel, &content),
                Err(err) => {
                    tracing::trace!(
                        path = %ignore_path,
                        error = %err,
                        "flm-box vfs_ignore: failed reading directory ignore file"
                    );
                }
            }
        }
    }
    local
}

/// Extracts the path of `entry_path` relative to `root_dir` (`""` when equal).
#[must_use]
pub(crate) fn vfs_rel_path<'a>(root_dir: &str, entry_path: &'a str) -> &'a str {
    let clean_root = root_dir.trim_end_matches('/');
    if entry_path == root_dir || entry_path == clean_root {
        return "";
    }
    if clean_root.is_empty() || root_dir == ROOT_SLASH {
        return entry_path.trim_start_matches('/');
    }
    entry_path
        .strip_prefix(clean_root)
        .map_or(entry_path, |rest| rest.trim_start_matches('/'))
}

/// Returns `true` when `entry_path` is ignored under `matcher` relative to `root_dir`.
#[must_use]
pub(crate) fn is_ignored_in_vfs(
    matcher: &IgnoreMatcher,
    root_dir: &str,
    entry_path: &str,
    is_dir: bool,
) -> bool {
    let rel = vfs_rel_path(root_dir, entry_path);
    !rel.is_empty() && matcher.is_ignored(rel, is_dir)
}
