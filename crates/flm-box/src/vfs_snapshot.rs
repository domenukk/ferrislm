//! Hierarchical `.gitignore` / `.jjignore` directory-pruning walker and POSIX stat-keyed
//! file & SHA-256 cache for [`crate::vfs_backends::OsBoxVfs`].

use std::{
    collections::BTreeMap,
    fs::Metadata,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use agent_vcs_core::{IgnoreMatcher, compute_sha256_hex};

use crate::vfs::{BoxError, ROOT_SLASH, VfsSnapshotEntry, normalize_vfs_path};

/// Maximum file size (`16 MiB`) included in a working-copy VFS Merkle tree snapshot (`L64.4`).
const MAX_SNAPSHOT_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum number of cached file entries retained per [`HostSnapshotCache`].
const MAX_SNAPSHOT_CACHE_ENTRIES: usize = 16_384;

/// Maximum aggregate byte footprint (`128 MiB`) retained per [`HostSnapshotCache`].
const MAX_SNAPSHOT_CACHE_TOTAL_BYTES: usize = 128 * 1024 * 1024;

/// Directory-name prefix for Cargo build artifact directories (`target`, `target_*`).
const CARGO_TARGET_DIR_PREFIX: &str = "target";

/// Workspace allowlist control file always preserved during VFS snapshotting.
const BLOAT_ALLOWLIST_FILENAME: &str = ".flm_allow_large";

/// Build, VCS, and dependency artifact directory names skipped unconditionally before `.gitignore`.
const SNAPSHOT_SKIP_DIR_NAMES: [&str; 12] = [
    ".jj",
    ".git",
    "target",
    "models",
    "node_modules",
    ".dart_tool",
    "build",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
];

/// Model weight file extensions skipped unconditionally before reading bytes.
const MODEL_WEIGHT_EXTENSIONS: [&str; 3] = ["safetensors", "gguf", "flmprefix"];

#[derive(Debug, Clone, PartialEq, Eq)]
struct HostFileStatKey {
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    mtime_sec: i64,
    #[cfg(unix)]
    mtime_nsec: i64,
    #[cfg(unix)]
    ctime_sec: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
    #[cfg(not(unix))]
    modified: Option<std::time::SystemTime>,
}

impl HostFileStatKey {
    fn from_metadata(meta: &Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            Self {
                len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
                mtime_sec: meta.mtime(),
                mtime_nsec: meta.mtime_nsec(),
                ctime_sec: meta.ctime(),
                ctime_nsec: meta.ctime_nsec(),
            }
        }
        #[cfg(not(unix))]
        {
            let modified = match meta.modified() {
                Ok(ts) => Some(ts),
                Err(err) => {
                    tracing::trace!(error = %err, "HostFileStatKey: file mtime unavailable");
                    None
                }
            };
            Self {
                len: meta.len(),
                modified,
            }
        }
    }
}

#[derive(Debug, Clone)]
struct CachedHostBlob {
    stat_key: HostFileStatKey,
    bytes: Arc<[u8]>,
    sha256_hex: String,
}

#[derive(Debug, Default)]
struct HostSnapshotCacheInner {
    entries: BTreeMap<PathBuf, CachedHostBlob>,
    total_bytes: usize,
}

impl HostSnapshotCacheInner {
    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    fn remove_path(&mut self, host_path: &Path) {
        if let Some(removed) = self.entries.remove(host_path) {
            self.total_bytes = self.total_bytes.saturating_sub(removed.bytes.len());
        }
    }

    fn insert_bounded(
        &mut self,
        host_path: PathBuf,
        stat_key: HostFileStatKey,
        bytes: Arc<[u8]>,
        sha256_hex: String,
    ) {
        if bytes.len() > MAX_SNAPSHOT_CACHE_TOTAL_BYTES {
            return;
        }
        self.remove_path(&host_path);
        if self.entries.len() >= MAX_SNAPSHOT_CACHE_ENTRIES
            || self.total_bytes.saturating_add(bytes.len()) > MAX_SNAPSHOT_CACHE_TOTAL_BYTES
        {
            self.clear();
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes.len());
        let _prev = self.entries.insert(
            host_path,
            CachedHostBlob {
                stat_key,
                bytes,
                sha256_hex,
            },
        );
    }
}

/// Thread-safe `(inode, mtime, ctime, size)` snapshot & SHA-256 cache shared across cloned [`crate::vfs_backends::OsBoxVfs`] handles.
#[derive(Debug, Clone, Default)]
pub(crate) struct HostSnapshotCache {
    inner: Arc<Mutex<HostSnapshotCacheInner>>,
}

impl HostSnapshotCache {
    /// Evicts a single mutated host path from the snapshot cache.
    pub(crate) fn invalidate_path(&self, host_path: &Path) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.remove_path(host_path);
    }

    /// Clears all cached entries (invoked on directory removals or cross-path renames).
    pub(crate) fn clear(&self) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clear();
    }

    fn read_or_cached(
        &self,
        host_path: &Path,
        vfs_key: &str,
        meta: &Metadata,
    ) -> Result<VfsSnapshotEntry, BoxError> {
        let stat_key = HostFileStatKey::from_metadata(meta);
        {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(hit) = guard.entries.get(host_path)
                && hit.stat_key == stat_key
            {
                return Ok(VfsSnapshotEntry {
                    bytes: Arc::clone(&hit.bytes),
                    cached_sha256: Some(hit.sha256_hex.clone()),
                });
            }
        }
        let raw_bytes = std::fs::read(host_path).map_err(|err| BoxError::IoError {
            path: vfs_key.to_owned(),
            detail: err.to_string(),
        })?;
        let sha256_hex = compute_sha256_hex(&raw_bytes);
        let shared_bytes: Arc<[u8]> = Arc::from(raw_bytes);
        {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.insert_bounded(
                host_path.to_path_buf(),
                stat_key,
                Arc::clone(&shared_bytes),
                sha256_hex.clone(),
            );
        }
        Ok(VfsSnapshotEntry {
            bytes: shared_bytes,
            cached_sha256: Some(sha256_hex),
        })
    }
}

struct SnapshotWalkContext<'a> {
    base_host: &'a Path,
    virtual_root: &'a str,
    cache: &'a HostSnapshotCache,
    out: &'a mut BTreeMap<String, VfsSnapshotEntry>,
}

/// Walks `base_host` recursively, pruning `.git/info/exclude`, `.gitignore`, and `.jjignore`
/// paths before `read_dir` / `std::fs::read` and returning zero-copy [`VfsSnapshotEntry`] records.
pub(crate) fn collect_host_entries_ignoring(
    base_host: &Path,
    virtual_root: &str,
    cache: &HostSnapshotCache,
    out: &mut BTreeMap<String, VfsSnapshotEntry>,
) -> Result<(), BoxError> {
    if !base_host.exists() {
        return Ok(());
    }
    let root_matcher = build_root_ignore_matcher(base_host);
    let mut ctx = SnapshotWalkContext {
        base_host,
        virtual_root,
        cache,
        out,
    };
    walk_directory(&mut ctx, base_host, &root_matcher)
}

/// Walks `base_host` recursively and collects raw `Vec<u8>` buffers for [`crate::vfs::BoxVfs::snapshot_files`].
pub(crate) fn collect_host_files_ignoring(
    base_host: &Path,
    virtual_root: &str,
    cache: &HostSnapshotCache,
    out: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), BoxError> {
    let mut entries = BTreeMap::new();
    collect_host_entries_ignoring(base_host, virtual_root, cache, &mut entries)?;
    for (path, entry) in entries {
        let _prev = out.insert(path, entry.bytes.as_ref().to_vec());
    }
    Ok(())
}

fn build_root_ignore_matcher(base_host: &Path) -> IgnoreMatcher {
    let mut matcher = IgnoreMatcher::new();
    let exclude_paths: Vec<String> = matcher.root_exclude_paths().to_vec();
    for rel_exclude in exclude_paths {
        let exclude_file = base_host.join(&rel_exclude);
        if exclude_file.is_file() {
            match std::fs::read_to_string(&exclude_file) {
                Ok(content) => matcher.add_ignore_content("", &content),
                Err(err) => {
                    tracing::debug!(
                        path = %exclude_file.display(),
                        error = %err,
                        "flm-box vfs_snapshot: failed reading root exclude file"
                    );
                }
            }
        }
    }
    matcher
}

fn extend_matcher_for_directory(
    parent_matcher: &IgnoreMatcher,
    base_host: &Path,
    current_host: &Path,
) -> IgnoreMatcher {
    let dir_rel_posix = match current_host.strip_prefix(base_host) {
        Ok(rel) => rel.to_string_lossy().replace('\\', ROOT_SLASH),
        Err(err) => {
            tracing::trace!(
                base = %base_host.display(),
                current = %current_host.display(),
                error = %err,
                "flm-box vfs_snapshot: current_host outside base_host prefix"
            );
            String::new()
        }
    };
    let mut local_matcher = parent_matcher.clone();
    for ignore_name in parent_matcher.scoped_ignore_filenames() {
        let ignore_path = current_host.join(ignore_name);
        if ignore_path.is_file() {
            match std::fs::read_to_string(&ignore_path) {
                Ok(content) => local_matcher.add_ignore_content(&dir_rel_posix, &content),
                Err(err) => {
                    tracing::debug!(
                        path = %ignore_path.display(),
                        error = %err,
                        "flm-box vfs_snapshot: failed reading directory ignore file"
                    );
                }
            }
        }
    }
    local_matcher
}

fn has_skipped_name_or_ext(name: &str) -> bool {
    if SNAPSHOT_SKIP_DIR_NAMES.contains(&name) || name.starts_with(CARGO_TARGET_DIR_PREFIX) {
        return true;
    }
    Path::new(name).extension().is_some_and(|ext| {
        MODEL_WEIGHT_EXTENSIONS
            .iter()
            .any(|candidate| ext.eq_ignore_ascii_case(candidate))
    })
}

fn is_preserved_vcs_control_file(name: &str, matcher: &IgnoreMatcher) -> bool {
    name == BLOAT_ALLOWLIST_FILENAME
        || matcher
            .scoped_ignore_filenames()
            .iter()
            .any(|candidate| candidate == name)
}

fn walk_directory(
    ctx: &mut SnapshotWalkContext<'_>,
    current_host: &Path,
    parent_matcher: &IgnoreMatcher,
) -> Result<(), BoxError> {
    let local_matcher = extend_matcher_for_directory(parent_matcher, ctx.base_host, current_host);
    let read_dir = std::fs::read_dir(current_host).map_err(|err| BoxError::IoError {
        path: current_host.display().to_string(),
        detail: err.to_string(),
    })?;

    for entry_res in read_dir {
        let entry = entry_res.map_err(|err| BoxError::IoError {
            path: current_host.display().to_string(),
            detail: err.to_string(),
        })?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if has_skipped_name_or_ext(&name) {
            continue;
        }
        let path = entry.path();
        let rel = path
            .strip_prefix(ctx.base_host)
            .map_err(|err| BoxError::IoError {
                path: path.display().to_string(),
                detail: err.to_string(),
            })?;
        let rel_posix = rel.to_string_lossy().replace('\\', ROOT_SLASH);
        let file_type = entry.file_type().map_err(|err| BoxError::IoError {
            path: path.display().to_string(),
            detail: err.to_string(),
        })?;

        if file_type.is_dir() {
            if local_matcher.is_ignored(&rel_posix, true) {
                continue;
            }
            walk_directory(ctx, &path, &local_matcher)?;
        } else if file_type.is_file() {
            if !is_preserved_vcs_control_file(&name, &local_matcher)
                && local_matcher.is_ignored(&rel_posix, false)
            {
                continue;
            }
            let meta = match entry.metadata() {
                Ok(m) if m.len() > MAX_SNAPSHOT_FILE_BYTES => continue,
                Ok(m) => m,
                Err(meta_err) => {
                    tracing::debug!(
                        path = %path.display(),
                        error = %meta_err,
                        "flm-box vfs_snapshot: failed reading file metadata during snapshot"
                    );
                    continue;
                }
            };
            let vfs_key = normalize_vfs_path(ctx.virtual_root, &rel_posix)?;
            let snapshot_entry = ctx.cache.read_or_cached(&path, &vfs_key, &meta)?;
            let _prev = ctx.out.insert(vfs_key, snapshot_entry);
        }
    }
    Ok(())
}
