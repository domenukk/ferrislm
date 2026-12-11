//! Pure-Rust colocated `.git` directory initialization, loose object reading/writing,
//! tree/commit object construction, and atomic ref + reflog synchronization.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashSet},
    fs::{self, OpenOptions},
    io::Write as _,
    path::Path,
};

use sha1_smol::Sha1;

use crate::{
    JjTreeSyncError, atomic_io::write_file_atomic_synced, heal::verify_no_symlink_components,
};

/// Minimum valid byte size for a zlib-compressed Git loose object file (`2` header + `2` data + `4` Adler32).
pub const MIN_VALID_LOOSE_OBJECT_BYTES: u64 = 8;

/// Standard length of a SHA-1 hex digest string.
pub const SHA1_HEX_LEN: usize = 40;

/// Number of hex characters in the fanout directory of `.git/objects/<xx>/<yy...>`.
pub const GIT_OBJECT_FANOUT_HEX_LEN: usize = 2;

/// All-zero SHA-1 hex string representing the null parent in Git reflogs.
pub const ZERO_SHA1_HEX: &str = "0000000000000000000000000000000000000000";

/// Default Git branch name.
pub const DEFAULT_GIT_BRANCH: &str = "main";

/// Git tree entry mode for a regular non-executable file.
pub const GIT_FILE_MODE_REGULAR: &str = "100644";

/// Git tree entry mode for a subdirectory (`tree` object).
pub const GIT_FILE_MODE_DIR: &str = "40000";

/// Git tree entry mode for a submodule (`gitlink`).
pub const GIT_FILE_MODE_SUBMODULE: &str = "160000";

/// Default fallback Git author name when caller passes an empty string.
pub const DEFAULT_FALLBACK_AUTHOR_NAME: &str = "vcs";

/// Default fallback Git author email when caller passes an empty string.
pub const DEFAULT_FALLBACK_AUTHOR_EMAIL: &str = "vcs@localhost";

/// Default zlib compression level (`6`) used when writing Git loose objects.
pub const ZLIB_DEFAULT_COMPRESSION_LEVEL: u8 = 6;

/// Maximum decompressed byte size for a single Git loose object (`64 MiB`).
pub const MAX_GIT_LOOSE_OBJECT_BYTES: usize = 64 * 1024 * 1024;
const MAX_GIT_LOOSE_OBJECT_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum directory nesting depth allowed when reading or writing Git tree objects.
pub const MAX_GIT_TREE_DEPTH: usize = 64;

/// Maximum number of file entries allowed in a single Git tree hierarchy.
pub const MAX_GIT_TREE_ENTRIES: usize = 100_000;

const NTFS_SHORT_GIT_PREFIX: &str = "git~";
const NTFS_SHORT_JJ_PREFIX: &str = "jj~";

/// Returns `true` if path component `segment` refers to `.git` or `.jj` metadata.
///
/// Covers case-insensitive spellings, trailing Windows dots/spaces, NTFS alternate
/// data streams, and NTFS 8.3 shortnames (`git~*`, `jj~*`).
#[must_use]
pub fn is_forbidden_vcs_path_segment(segment: &str) -> bool {
    let without_ads = segment.split(':').next().unwrap_or(segment);
    let trimmed = without_ads.trim_end_matches([' ', '.']);
    if trimmed.eq_ignore_ascii_case(".git") || trimmed.eq_ignore_ascii_case(".jj") {
        return true;
    }
    let has_git_short = trimmed
        .get(..NTFS_SHORT_GIT_PREFIX.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(NTFS_SHORT_GIT_PREFIX))
        && trimmed.len() > NTFS_SHORT_GIT_PREFIX.len();
    let has_jj_short = trimmed
        .get(..NTFS_SHORT_JJ_PREFIX.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(NTFS_SHORT_JJ_PREFIX))
        && trimmed.len() > NTFS_SHORT_JJ_PREFIX.len();
    has_git_short || has_jj_short
}

/// Returns `true` if any `/` or `\` component of `path` matches [`is_forbidden_vcs_path_segment`].
#[must_use]
pub fn contains_forbidden_vcs_segment(path: &str) -> bool {
    path.split(['/', '\\']).any(is_forbidden_vcs_path_segment)
}

const DEFAULT_GIT_CONFIG: &str = "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\tlogallrefupdates = true\n";

/// Specification for writing a pure-Rust commit and working tree to a colocated `.git` repository.
#[derive(Debug, Clone)]
pub struct ColocatedGitCommitSpec<'a, V: AsRef<[u8]> = Vec<u8>> {
    /// Target branch name (e.g. `"main"`).
    pub branch: &'a str,
    /// Author/committer display name.
    pub author_name: &'a str,
    /// Author/committer email address.
    pub author_email: &'a str,
    /// Commit timestamp in seconds since UNIX epoch.
    pub timestamp_secs: u64,
    /// Full commit message (including `Change-Id:` and attribution trailers).
    pub message: &'a str,
    /// Workspace-relative file map (`"src/lib.rs" -> bytes`).
    pub files: &'a BTreeMap<String, V>,
}

/// Returns `true` if `workspace_root` is a non-temporary subdirectory of an existing parent `.git` repo.
#[must_use]
pub fn is_nested_under_parent_git_repo(workspace_root: &Path) -> bool {
    if workspace_root.starts_with(std::env::temp_dir()) {
        return false;
    }
    workspace_root
        .ancestors()
        .skip(1)
        .any(|ancestor| ancestor.join(".git").exists())
}

/// Initializes a colocated `.git` directory at `workspace_root/.git` in pure Rust
/// (with zero `git` CLI subprocesses), and ensures `.jj/` is listed in `.git/info/exclude`.
///
/// Returns `Ok(false)` if `workspace_root` is a subdirectory of an existing non-temp Git repo.
///
/// # Errors
///
/// Returns [`JjTreeSyncError`] if directory creation or atomic file writes fail.
pub fn ensure_git_dir_initialized(
    workspace_root: &Path,
    default_branch: &str,
) -> Result<bool, JjTreeSyncError> {
    let git_dir = workspace_root.join(".git");
    verify_no_symlink_components(workspace_root, &git_dir)?;
    if !git_dir.exists() && is_nested_under_parent_git_repo(workspace_root) {
        tracing::debug!(
            path = %workspace_root.display(),
            "Skipping colocated .git initialization inside subdirectory of existing parent git repo"
        );
        return Ok(false);
    }

    for sub in [
        "objects/info",
        "objects/pack",
        "refs/heads",
        "refs/tags",
        "info",
        "logs/refs/heads",
    ] {
        let dir = git_dir.join(sub);
        verify_no_symlink_components(workspace_root, &dir)?;
        fs::create_dir_all(&dir).map_err(|err| JjTreeSyncError::IoError {
            path: dir.display().to_string(),
            detail: err.to_string(),
        })?;
        verify_no_symlink_components(workspace_root, &dir)?;
    }

    let head_path = git_dir.join("HEAD");
    verify_no_symlink_components(workspace_root, &head_path)?;
    if !head_path.exists() {
        ensure_git_head_symbolic_ref(workspace_root, default_branch)?;
    }

    let config_path = git_dir.join("config");
    verify_no_symlink_components(workspace_root, &config_path)?;
    if !config_path.exists() {
        write_file_atomic_synced(&config_path, DEFAULT_GIT_CONFIG.as_bytes())?;
    }

    ensure_git_info_exclude_entries(workspace_root, &[".jj/"])?;
    Ok(true)
}

/// Writes `ref: refs/heads/<branch>\n` to `workspace_root/.git/HEAD` atomically.
///
/// # Errors
///
/// Returns [`JjTreeSyncError`] if the atomic write fails.
/// Validates that `branch` is a safe Git branch name under `refs/heads/` without path traversal,
/// NUL/control bytes, leading/trailing slashes or dots, or `.lock` suffixes.
#[must_use]
pub fn is_safe_git_branch_name(branch: &str) -> bool {
    let has_lock_ext = |s: &str| {
        Path::new(s)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("lock"))
    };
    if branch.is_empty()
        || branch.starts_with('/')
        || branch.ends_with('/')
        || branch.starts_with('.')
        || branch.ends_with('.')
        || has_lock_ext(branch)
        || branch.contains("..")
        || branch.contains("//")
        || branch.contains("@{")
        || branch.contains('\\')
        || branch.chars().any(|c| {
            c.is_control() || c.is_whitespace() || matches!(c, '~' | '^' | ':' | '?' | '*' | '[')
        })
    {
        return false;
    }
    branch
        .split('/')
        .all(|seg| !seg.is_empty() && !seg.starts_with('.') && !has_lock_ext(seg))
}

/// Ensures `.git/HEAD` points symbolically to `refs/heads/<branch>`.
///
/// # Errors
///
/// Returns [`JjTreeSyncError`] if `branch` is unsafe or `.git/HEAD` cannot be written atomically.
pub fn ensure_git_head_symbolic_ref(
    workspace_root: &Path,
    branch: &str,
) -> Result<(), JjTreeSyncError> {
    if !is_safe_git_branch_name(branch) {
        return Err(JjTreeSyncError::CorruptObject {
            object_id: branch.to_owned(),
            detail: "unsafe or invalid Git branch name".to_owned(),
        });
    }
    let head_path = workspace_root.join(".git/HEAD");
    verify_no_symlink_components(workspace_root, &head_path)?;
    let content = format!("ref: refs/heads/{branch}\n");
    write_file_atomic_synced(&head_path, content.as_bytes())
}

/// Ensures `.git/info/exclude` contains `.jj/` and all `extra_entries`.
///
/// # Errors
///
/// Returns [`JjTreeSyncError`] if `.git/info/exclude` cannot be updated.
pub fn ensure_git_info_exclude_entries(
    workspace_root: &Path,
    extra_entries: &[&str],
) -> Result<(), JjTreeSyncError> {
    let exclude_path = workspace_root.join(".git/info/exclude");
    verify_no_symlink_components(workspace_root, &exclude_path)?;
    let existing = match fs::read_to_string(&exclude_path) {
        Ok(text) => text,
        Err(err) => {
            tracing::trace!(error = %err, "No existing .git/info/exclude; creating fresh");
            String::new()
        }
    };
    let mut lines: Vec<String> = existing.lines().map(str::to_owned).collect();
    let mut modified = false;
    for default_exclude in [".jj/", ".vcs_session.flock"] {
        let present = lines
            .iter()
            .any(|l| l.trim() == default_exclude || l.trim() == format!("/{default_exclude}"));
        if !present {
            lines.push(default_exclude.to_owned());
            modified = true;
        }
    }
    for &entry in extra_entries {
        let trimmed = entry.trim();
        if !trimmed.is_empty() && !lines.iter().any(|l| l.trim() == trimmed) {
            lines.push(trimmed.to_owned());
            modified = true;
        }
    }
    if modified || !exclude_path.exists() {
        let mut joined = lines.join("\n");
        if !joined.ends_with('\n') {
            joined.push('\n');
        }
        verify_no_symlink_components(workspace_root, &exclude_path)?;
        write_file_atomic_synced(&exclude_path, joined.as_bytes())?;
    }
    Ok(())
}

/// Reads the current branch name from `.git/HEAD` (defaults to [`DEFAULT_GIT_BRANCH`]).
#[must_use]
pub fn read_git_head_branch(workspace_root: &Path) -> String {
    let head_path = workspace_root.join(".git/HEAD");
    let Ok(raw) = fs::read_to_string(&head_path) else {
        return DEFAULT_GIT_BRANCH.to_owned();
    };
    let trimmed = raw.trim();
    if let Some(branch) = trimmed.strip_prefix("ref: refs/heads/") {
        if is_safe_git_branch_name(branch) {
            return branch.to_owned();
        }
        tracing::warn!(
            branch,
            "Rejected unsafe or traversal symbolic branch ref in .git/HEAD; using default branch"
        );
    }
    DEFAULT_GIT_BRANCH.to_owned()
}

/// Reads the 40-char SHA-1 hex commit ID for `branch` from `.git/refs/heads/<branch>` or `.git/packed-refs`.
#[must_use]
pub fn read_git_branch_commit_hex(workspace_root: &Path, branch: &str) -> Option<String> {
    if !is_safe_git_branch_name(branch) {
        return None;
    }
    let ref_path = workspace_root.join(".git/refs/heads").join(branch);
    match fs::read_to_string(&ref_path) {
        Ok(raw) => {
            let hex = raw.trim();
            if is_valid_sha1_hex(hex) {
                return Some(hex.to_ascii_lowercase());
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, path = %ref_path.display(), "Loose branch ref not readable; checking packed-refs");
        }
    }
    let packed_path = workspace_root.join(".git/packed-refs");
    let Ok(packed) = fs::read_to_string(&packed_path) else {
        return None;
    };
    let target_ref = format!("refs/heads/{branch}");
    for line in packed.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') || trimmed.starts_with('^') {
            continue;
        }
        if let Some((sha, rname)) = trimmed.split_once(' ')
            && rname.trim() == target_ref
            && is_valid_sha1_hex(sha)
        {
            return Some(sha.to_ascii_lowercase());
        }
    }
    None
}

/// Returns `true` if `s` is a valid non-zero 40-character hexadecimal SHA-1 digest.
#[must_use]
pub fn is_valid_sha1_hex(s: &str) -> bool {
    s.len() == SHA1_HEX_LEN && s != ZERO_SHA1_HEX && s.chars().all(|c| c.is_ascii_hexdigit())
}

/// Computes the 20-byte Git SHA-1 digest of `(obj_type, payload)`.
#[must_use]
pub fn compute_git_object_sha1(obj_type: &str, payload: &[u8]) -> [u8; 20] {
    let header = format!("{obj_type} {}\0", payload.len());
    let mut sha1 = Sha1::new();
    sha1.update(header.as_bytes());
    sha1.update(payload);
    sha1.digest().bytes()
}

/// Returns the `(fanout_2, rest_38)` path components of a 40-char SHA-1 hex string.
#[must_use]
pub fn split_sha1_fanout(sha_hex: &str) -> (&str, &str) {
    sha_hex
        .split_at_checked(GIT_OBJECT_FANOUT_HEX_LEN)
        .unwrap_or((sha_hex, ""))
}

/// Writes a Git loose object (`"blob"`, `"tree"`, or `"commit"`) into `git_dir/objects/xx/yy...`
/// using zlib compression and [`write_file_atomic_synced`].
///
/// # Errors
///
/// Returns [`JjTreeSyncError`] if writing the loose object fails.
pub fn write_git_loose_object_synced(
    git_dir: &Path,
    obj_type: &str,
    payload: &[u8],
) -> Result<([u8; 20], String), JjTreeSyncError> {
    let header = format!("{obj_type} {}\0", payload.len());
    let mut raw_obj = Vec::with_capacity(header.len() + payload.len());
    raw_obj.extend_from_slice(header.as_bytes());
    raw_obj.extend_from_slice(payload);

    let mut sha1 = Sha1::new();
    sha1.update(&raw_obj);
    let sha_bytes = sha1.digest().bytes();
    let sha_hex = hex::encode(sha_bytes);

    let (fanout, rest) = split_sha1_fanout(&sha_hex);
    let obj_path = git_dir.join("objects").join(fanout).join(rest);
    verify_no_symlink_components(git_dir, &obj_path)?;
    let already_valid = match fs::symlink_metadata(&obj_path) {
        Ok(m) => {
            !m.file_type().is_symlink() && m.is_file() && m.len() >= MIN_VALID_LOOSE_OBJECT_BYTES
        }
        Err(err) => {
            tracing::trace!(error = %err, path = %obj_path.display(), "loose object not yet present");
            false
        }
    };
    if !already_valid {
        let compressed =
            miniz_oxide::deflate::compress_to_vec_zlib(&raw_obj, ZLIB_DEFAULT_COMPRESSION_LEVEL);
        write_file_atomic_synced(&obj_path, &compressed)?;
    }
    Ok((sha_bytes, sha_hex))
}

/// Reads and verifies a Git loose object (`(obj_type, payload)`) by its 40-char SHA-1 hex ID.
///
/// # Errors
///
/// Returns [`JjTreeSyncError`] if the object is missing, `< 8` bytes, corrupt zlib, or fails SHA-1 verification.
pub fn read_git_loose_object(
    git_dir: &Path,
    sha1_hex: &str,
) -> Result<(String, Vec<u8>), JjTreeSyncError> {
    if !is_valid_sha1_hex(sha1_hex) {
        return Err(JjTreeSyncError::CorruptObject {
            object_id: sha1_hex.to_owned(),
            detail: "invalid 40-char SHA-1 hex string".to_owned(),
        });
    }
    let (fanout, rest) = split_sha1_fanout(sha1_hex);
    let obj_path = git_dir.join("objects").join(fanout).join(rest);
    let meta = fs::metadata(&obj_path).map_err(|err| JjTreeSyncError::CorruptObject {
        object_id: sha1_hex.to_owned(),
        detail: format!("metadata read failed: {err}"),
    })?;
    if meta.len() < MIN_VALID_LOOSE_OBJECT_BYTES {
        return Err(JjTreeSyncError::CorruptObject {
            object_id: sha1_hex.to_owned(),
            detail: format!("truncated loose object ({} bytes)", meta.len()),
        });
    }
    if meta.len() > MAX_GIT_LOOSE_OBJECT_FILE_BYTES {
        return Err(JjTreeSyncError::CorruptObject {
            object_id: sha1_hex.to_owned(),
            detail: format!(
                "compressed loose object ({} bytes) exceeds max {MAX_GIT_LOOSE_OBJECT_FILE_BYTES}",
                meta.len()
            ),
        });
    }
    let compressed = fs::read(&obj_path).map_err(|err| JjTreeSyncError::CorruptObject {
        object_id: sha1_hex.to_owned(),
        detail: format!("read failed: {err}"),
    })?;
    if (compressed.len() as u64) < MIN_VALID_LOOSE_OBJECT_BYTES {
        return Err(JjTreeSyncError::CorruptObject {
            object_id: sha1_hex.to_owned(),
            detail: format!("truncated loose object ({} bytes)", compressed.len()),
        });
    }
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(
        &compressed,
        MAX_GIT_LOOSE_OBJECT_BYTES,
    )
    .map_err(|err| JjTreeSyncError::CorruptObject {
        object_id: sha1_hex.to_owned(),
        detail: format!("zlib inflate failed: {err:?}"),
    })?;
    verify_raw_loose_object_sha1_and_split(&raw, sha1_hex)
}

fn verify_raw_loose_object_sha1_and_split(
    raw: &[u8],
    expected_sha1_hex: &str,
) -> Result<(String, Vec<u8>), JjTreeSyncError> {
    let mut sha1 = Sha1::new();
    sha1.update(raw);
    let actual_hex = hex::encode(sha1.digest().bytes());
    if !actual_hex.eq_ignore_ascii_case(expected_sha1_hex) {
        return Err(JjTreeSyncError::CorruptObject {
            object_id: expected_sha1_hex.to_owned(),
            detail: format!("SHA-1 mismatch (computed {actual_hex})"),
        });
    }
    let Some(nul_pos) = raw.iter().position(|&b| b == 0) else {
        return Err(JjTreeSyncError::CorruptObject {
            object_id: expected_sha1_hex.to_owned(),
            detail: "missing NUL header separator".to_owned(),
        });
    };
    let header_str = std::str::from_utf8(raw.get(..nul_pos).unwrap_or(&[])).map_err(|err| {
        JjTreeSyncError::CorruptObject {
            object_id: expected_sha1_hex.to_owned(),
            detail: format!("invalid UTF-8 header: {err}"),
        }
    })?;
    let obj_type = header_str
        .split_once(' ')
        .map_or(header_str, |(t, _)| t)
        .to_owned();
    let payload = raw.get(nul_pos + 1..).unwrap_or(&[]).to_vec();
    Ok((obj_type, payload))
}

fn git_tree_entry_cmp(a_name: &str, a_is_dir: bool, b_name: &str, b_is_dir: bool) -> Ordering {
    let a_bytes = a_name.as_bytes();
    let b_bytes = b_name.as_bytes();
    let common = a_bytes.len().min(b_bytes.len());
    for idx in 0..common {
        match a_bytes.get(idx).cmp(&b_bytes.get(idx)) {
            Ordering::Equal => {}
            non_eq => return non_eq,
        }
    }
    let a_next = if a_bytes.len() > common {
        a_bytes.get(common).copied()
    } else if a_is_dir {
        Some(b'/')
    } else {
        None
    };
    let b_next = if b_bytes.len() > common {
        b_bytes.get(common).copied()
    } else if b_is_dir {
        Some(b'/')
    } else {
        None
    };
    a_next.cmp(&b_next)
}

fn write_git_tree_recursive<V: AsRef<[u8]>>(
    git_dir: &Path,
    files: &BTreeMap<String, V>,
) -> Result<[u8; 20], JjTreeSyncError> {
    if files.len() > MAX_GIT_TREE_ENTRIES {
        return Err(JjTreeSyncError::CorruptObject {
            object_id: "tree".to_owned(),
            detail: format!(
                "tree entry count {} exceeds max {MAX_GIT_TREE_ENTRIES}",
                files.len()
            ),
        });
    }
    let mut sorted_entries: Vec<(&str, &[u8])> = Vec::with_capacity(files.len());
    for (raw_path, content) in files {
        let clean = raw_path.trim_matches('/');
        if clean.is_empty()
            || clean.contains('\0')
            || clean.contains('\\')
            || clean.split('/').any(|seg| {
                seg.is_empty() || seg == "." || seg == ".." || is_forbidden_vcs_path_segment(seg)
            })
        {
            continue;
        }
        sorted_entries.push((clean, content.as_ref()));
    }
    sorted_entries.sort_by_key(|(a, _)| *a);
    sorted_entries.dedup_by(|(a, _), (b, _)| *a == *b);
    write_git_tree_prefix_range(git_dir, &sorted_entries, 0, 0)
}

fn write_git_tree_prefix_range(
    git_dir: &Path,
    entries_slice: &[(&str, &[u8])],
    prefix_len: usize,
    depth: usize,
) -> Result<[u8; 20], JjTreeSyncError> {
    if depth > MAX_GIT_TREE_DEPTH {
        return Err(JjTreeSyncError::CorruptObject {
            object_id: "tree".to_owned(),
            detail: format!("Git tree nesting depth {depth} exceeds max {MAX_GIT_TREE_DEPTH}"),
        });
    }
    let mut entries: Vec<(String, bool, &'static str, [u8; 20])> = Vec::new();
    let mut idx = 0usize;
    while let Some(&(full_path, content)) = entries_slice.get(idx) {
        let Some(rel_str) = full_path.get(prefix_len..) else {
            idx += 1;
            continue;
        };
        if let Some((dir_name, _rest)) = rel_str.split_once('/') {
            let next_prefix_len = prefix_len + dir_name.len() + 1;
            let Some(dir_prefix) = full_path.get(..next_prefix_len) else {
                idx += 1;
                continue;
            };
            let mut group_end = idx + 1;
            while let Some(&(cand_path, _)) = entries_slice.get(group_end) {
                if cand_path.starts_with(dir_prefix) {
                    group_end += 1;
                } else {
                    break;
                }
            }
            let group = entries_slice.get(idx..group_end).unwrap_or(&[]);
            let child_sha =
                write_git_tree_prefix_range(git_dir, group, next_prefix_len, depth + 1)?;
            entries.push((dir_name.to_owned(), true, GIT_FILE_MODE_DIR, child_sha));
            idx = group_end;
        } else {
            let (blob_sha, _hex) = write_git_loose_object_synced(git_dir, "blob", content)?;
            entries.push((rel_str.to_owned(), false, GIT_FILE_MODE_REGULAR, blob_sha));
            idx += 1;
        }
    }

    entries.sort_by(|(a_name, a_dir, _, _), (b_name, b_dir, _, _)| {
        git_tree_entry_cmp(a_name, *a_dir, b_name, *b_dir)
    });

    let mut tree_raw = Vec::new();
    for (name, _is_dir, mode, sha) in entries {
        tree_raw.extend_from_slice(mode.as_bytes());
        tree_raw.push(b' ');
        tree_raw.extend_from_slice(name.as_bytes());
        tree_raw.push(0);
        tree_raw.extend_from_slice(&sha);
    }
    let (tree_sha, _hex) = write_git_loose_object_synced(git_dir, "tree", &tree_raw)?;
    Ok(tree_sha)
}

/// Writes a complete Git commit, tree hierarchy, and blob objects to `workspace_root/.git`
/// in pure Rust and atomically updates `.git/refs/heads/<branch>`, `.git/HEAD`, and reflogs.
///
/// Returns `Ok(None)` if `workspace_root` is nested inside a non-temp parent Git repo.
///
/// # Errors
///
/// Returns [`JjTreeSyncError`] if object writing or ref synchronization fails.
pub fn write_colocated_git_commit_pure_rust<V: AsRef<[u8]>>(
    workspace_root: &Path,
    spec: &ColocatedGitCommitSpec<'_, V>,
) -> Result<Option<String>, JjTreeSyncError> {
    if !is_safe_git_branch_name(spec.branch) {
        return Err(JjTreeSyncError::CorruptObject {
            object_id: spec.branch.to_owned(),
            detail: "unsafe or invalid Git branch name".to_owned(),
        });
    }
    if !ensure_git_dir_initialized(workspace_root, spec.branch)? {
        return Ok(None);
    }
    let git_dir = workspace_root.join(".git");
    let branch_ref_path = git_dir.join("refs/heads").join(spec.branch);
    verify_no_symlink_components(workspace_root, &branch_ref_path)?;
    let head_log_path = git_dir.join("logs/HEAD");
    let branch_log_path = git_dir.join("logs/refs/heads").join(spec.branch);
    verify_no_symlink_components(workspace_root, &head_log_path)?;
    verify_no_symlink_components(workspace_root, &branch_log_path)?;

    let root_tree_sha = write_git_tree_recursive(&git_dir, spec.files)?;
    let root_tree_hex = hex::encode(root_tree_sha);

    let empty_pruned = HashSet::new();
    let prev_head_hex = read_git_branch_commit_hex(workspace_root, spec.branch).filter(|sha| {
        crate::heal::is_git_commit_deeply_intact(&git_dir, sha)
            || crate::heal::is_packed_commit_candidate(&git_dir, sha, &empty_pruned)
    });

    let clean_name = sanitize_git_ident(spec.author_name, DEFAULT_FALLBACK_AUTHOR_NAME);
    let clean_email = sanitize_git_ident(spec.author_email, DEFAULT_FALLBACK_AUTHOR_EMAIL);
    let sig_line = format!("{clean_name} <{clean_email}> {} +0000", spec.timestamp_secs);
    let commit_body = format_git_commit_body(
        &root_tree_hex,
        prev_head_hex.as_deref(),
        &sig_line,
        spec.message,
    );

    let (_commit_sha, commit_hex) =
        write_git_loose_object_synced(&git_dir, "commit", commit_body.as_bytes())?;

    verify_no_symlink_components(workspace_root, &branch_ref_path)?;
    write_file_atomic_synced(&branch_ref_path, format!("{commit_hex}\n").as_bytes())?;
    ensure_git_head_symbolic_ref(workspace_root, spec.branch)?;

    let old_hex = prev_head_hex.as_deref().unwrap_or(ZERO_SHA1_HEX);
    let subject = spec.message.lines().next().unwrap_or("snapshot").trim();
    append_git_reflog_entry(
        workspace_root,
        &head_log_path,
        old_hex,
        &commit_hex,
        &sig_line,
        subject,
    );
    append_git_reflog_entry(
        workspace_root,
        &branch_log_path,
        old_hex,
        &commit_hex,
        &sig_line,
        subject,
    );

    Ok(Some(commit_hex))
}

fn format_git_commit_body(
    root_tree_hex: &str,
    parent_hex: Option<&str>,
    sig_line: &str,
    message: &str,
) -> String {
    let mut commit_body = format!("tree {root_tree_hex}\n");
    if let Some(parent) = parent_hex {
        commit_body.push_str("parent ");
        commit_body.push_str(parent);
        commit_body.push('\n');
    }
    commit_body.push_str("author ");
    commit_body.push_str(sig_line);
    commit_body.push_str("\ncommitter ");
    commit_body.push_str(sig_line);
    commit_body.push_str("\n\n");
    commit_body.push_str(message.trim_end_matches('\n'));
    commit_body.push('\n');
    commit_body
}

fn sanitize_git_ident(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|&c| c != '<' && c != '>' && c != '\n' && c != '\r' && c != '\0')
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn append_git_reflog_entry(
    workspace_root: &Path,
    log_path: &Path,
    old_hex: &str,
    new_hex: &str,
    sig_line: &str,
    subject: &str,
) {
    if let Err(err) = verify_no_symlink_components(workspace_root, log_path) {
        tracing::warn!(error = %err, path = %log_path.display(), "Refusing to append reflog through symlink component");
        return;
    }
    if let Some(parent) = log_path.parent() {
        if let Err(err) = verify_no_symlink_components(workspace_root, parent) {
            tracing::warn!(error = %err, path = %parent.display(), "Refusing to create reflog in symlinked parent");
            return;
        }
        if let Err(err) = fs::create_dir_all(parent) {
            tracing::trace!(error = %err, "Failed creating reflog parent dir");
            return;
        }
    }
    if let Err(err) = verify_no_symlink_components(workspace_root, log_path) {
        tracing::warn!(error = %err, path = %log_path.display(), "Refusing to open reflog after mkdir due to symlink component");
        return;
    }
    let line = format!("{old_hex} {new_hex} {sig_line}\tcommit: {subject}\n");
    match OpenOptions::new().create(true).append(true).open(log_path) {
        Ok(mut f) => {
            if let Err(err) = f.write_all(line.as_bytes()) {
                tracing::trace!(error = %err, "Failed appending reflog line");
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, "Failed opening reflog file");
        }
    }
}
