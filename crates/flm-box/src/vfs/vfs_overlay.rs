//! Branch scratch overlay [`BoxVfs`] wrapper (`L112.B.2`).

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::RwLock,
};

use crate::vfs::{
    BoxError, BoxVfs, DEFAULT_ROOT_PATH, PATH_SEP_CHAR, ROOT_SLASH, VfsDirEntry, VfsMetadata,
    VfsNodeKind, current_unix_timestamp_ms, normalize_vfs_path,
};

/// Relative subpath under the workspace root for branch scratch spill directories (`L112.B.2`).
pub const JJ_SCRATCH_BRANCHES_VFS_SUBPATH: &str = ".jj/scratch/branches";
/// Subdirectory inside a branch's scratch spill directory holding the materialized worktree (`L112.B.2`).
pub const JJ_SCRATCH_WORK_SUBDIR: &str = "work";

/// Overlay [`BoxVfs`] wrapper routing writes to `.jj/scratch/branches/<branch_id>/` and reads with fallback to `$C_0$` (`L112.B.2`).
#[derive(Debug)]
pub struct BranchOverlayVfs {
    base: std::sync::Arc<dyn BoxVfs>,
    branch_id: String,
    tombstones: RwLock<BTreeSet<String>>,
}

impl BranchOverlayVfs {
    /// Validates that `branch_id` is a safe non-empty single path segment without `/`, `\`, `..`, or control characters.
    ///
    /// # Errors
    /// Returns [`BoxError::PermissionDenied`] if `branch_id` is empty or contains unsafe path/control characters.
    pub fn validate_branch_id(branch_id: &str) -> Result<(), BoxError> {
        if branch_id.is_empty()
            || branch_id.trim() != branch_id
            || branch_id == "."
            || branch_id.contains("..")
            || branch_id.contains('/')
            || branch_id.contains('\\')
            || branch_id.chars().any(char::is_control)
        {
            return Err(BoxError::PermissionDenied {
                path: branch_id.to_owned(),
                reason: "invalid branch_id in BranchOverlayVfs: must be a non-empty single segment without '/', '\\', '..', or control characters"
                    .to_owned(),
            });
        }
        Ok(())
    }

    /// Creates a validated [`BranchOverlayVfs`] wrapping `base` (`$C_0$`) for `branch_id`.
    ///
    /// # Errors
    /// Returns [`BoxError::PermissionDenied`] if `branch_id` fails [`Self::validate_branch_id`].
    pub fn try_new(
        base: std::sync::Arc<dyn BoxVfs>,
        branch_id: impl Into<String>,
    ) -> Result<Self, BoxError> {
        let id = branch_id.into();
        Self::validate_branch_id(&id)?;
        Ok(Self {
            base,
            branch_id: id,
            tombstones: RwLock::new(BTreeSet::new()),
        })
    }

    /// Creates a new [`BranchOverlayVfs`] wrapping `base` (`$C_0$`) for `branch_id`.
    #[must_use]
    pub fn new(base: std::sync::Arc<dyn BoxVfs>, branch_id: impl Into<String>) -> Self {
        Self {
            base,
            branch_id: branch_id.into(),
            tombstones: RwLock::new(BTreeSet::new()),
        }
    }

    /// Returns the branch identifier associated with this overlay.
    #[must_use]
    pub fn branch_id(&self) -> &str {
        &self.branch_id
    }

    /// Returns the virtual path prefix for this branch's scratch overlay.
    #[must_use]
    pub fn scratch_prefix(&self) -> String {
        let root = self.base.root_path().trim_end_matches(PATH_SEP_CHAR);
        format!(
            "{root}/{JJ_SCRATCH_BRANCHES_VFS_SUBPATH}/{}",
            self.branch_id
        )
    }

    /// Maps a virtual path to `(canonical_base_path, scratch_overlay_path)`.
    ///
    /// # Errors
    /// Returns [`BoxError`] if `branch_id` is invalid or `path` fails VFS normalization / escapes the root.
    pub fn resolve_overlay_pair(&self, path: &str) -> Result<(String, String), BoxError> {
        Self::validate_branch_id(&self.branch_id)?;
        let norm = normalize_vfs_path(self.base.root_path(), path)?;
        let root = self.base.root_path().trim_end_matches(PATH_SEP_CHAR);
        let scratch_root = self.scratch_prefix();
        if norm == scratch_root || norm.starts_with(&format!("{scratch_root}/")) {
            return Ok((norm.clone(), norm));
        }
        let rel = norm
            .strip_prefix(root)
            .unwrap_or(&norm)
            .trim_start_matches(PATH_SEP_CHAR);
        let scratch_path = if rel.is_empty() {
            scratch_root
        } else {
            format!("{scratch_root}/{rel}")
        };
        Ok((norm, scratch_path))
    }

    /// Materializes `.jj/scratch/branches/<branch_id>/work/` on the host filesystem via $O(1)$ hardlinks (`L112.B.2`).
    ///
    /// # Errors
    /// Returns [`BoxError::PermissionDenied`] if `branch_id` is unsafe or [`BoxError::IoError`] if directory creation or linking fails.
    pub fn materialize_host_worktree(
        &self,
        host_workspace_root: &std::path::Path,
    ) -> Result<std::path::PathBuf, BoxError> {
        Self::validate_branch_id(&self.branch_id)?;
        let scratch_dir = host_workspace_root
            .join(JJ_SCRATCH_BRANCHES_VFS_SUBPATH)
            .join(&self.branch_id);
        let work_dir = scratch_dir.join(JJ_SCRATCH_WORK_SUBDIR);
        std::fs::create_dir_all(&work_dir).map_err(|err| BoxError::IoError {
            path: work_dir.display().to_string(),
            detail: format!("failed to create branch worktree dir: {err}"),
        })?;
        link_tree_recursive(host_workspace_root, &work_dir, true)?;
        if scratch_dir.is_dir() {
            link_tree_recursive(&scratch_dir, &work_dir, false)?;
        }
        Ok(work_dir)
    }
}

fn link_tree_recursive(
    src_root: &std::path::Path,
    dst_root: &std::path::Path,
    skip_vcs_and_target: bool,
) -> Result<(), BoxError> {
    let io_err = |p: &std::path::Path, msg: &str, err: std::io::Error| BoxError::IoError {
        path: p.display().to_string(),
        detail: format!("{msg}: {err}"),
    };
    let entries = std::fs::read_dir(src_root).map_err(|e| io_err(src_root, "read_dir", e))?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| io_err(src_root, "dir_entry", e))?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if (skip_vcs_and_target && matches!(name_str.as_ref(), ".jj" | ".git" | "target"))
            || (!skip_vcs_and_target && name_str.as_ref() == JJ_SCRATCH_WORK_SUBDIR)
        {
            continue;
        }
        let (src_path, dst_path) = (entry.path(), dst_root.join(&name));
        let file_type = entry
            .file_type()
            .map_err(|e| io_err(&src_path, "file_type", e))?;
        if file_type.is_dir() {
            std::fs::create_dir_all(&dst_path).map_err(|e| io_err(&dst_path, "create_dir", e))?;
            link_tree_recursive(&src_path, &dst_path, false)?;
        } else if file_type.is_file() {
            if dst_path.exists() {
                std::fs::remove_file(&dst_path).map_err(|e| io_err(&dst_path, "remove_file", e))?;
            }
            if let Err(err) = std::fs::hard_link(&src_path, &dst_path) {
                tracing::trace!(
                    error = %err,
                    src = %src_path.display(),
                    dst = %dst_path.display(),
                    "hard_link unavailable across branch worktree; falling back to copy"
                );
                let _n = std::fs::copy(&src_path, &dst_path)
                    .map_err(|e| io_err(&dst_path, "copy", e))?;
            }
        }
    }
    Ok(())
}

impl BoxVfs for BranchOverlayVfs {
    fn root_path(&self) -> &str {
        self.base.root_path()
    }
    fn read_file(&self, path: &str) -> Result<Vec<u8>, BoxError> {
        let (norm, scratch) = self.resolve_overlay_pair(path)?;
        if self
            .tombstones
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&norm)
        {
            return Err(BoxError::PathNotFound { path: norm });
        }
        if self.base.exists(&scratch) {
            return self.base.read_file(&scratch);
        }
        self.base.read_file(&norm)
    }
    fn write_file(&self, path: &str, contents: &[u8]) -> Result<(), BoxError> {
        let (norm, scratch) = self.resolve_overlay_pair(path)?;
        let _removed = self
            .tombstones
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&norm);
        self.base.write_file(&scratch, contents)
    }
    fn remove_file(&self, path: &str) -> Result<(), BoxError> {
        let (norm, scratch) = self.resolve_overlay_pair(path)?;
        let existed_in_scratch = self.base.exists(&scratch);
        let existed_in_base = self.base.exists(&norm);
        if existed_in_scratch {
            self.base.remove_file(&scratch)?;
        }
        if !existed_in_scratch && !existed_in_base {
            return Err(BoxError::PathNotFound { path: norm });
        }
        let _inserted = self
            .tombstones
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(norm);
        Ok(())
    }
    fn remove_dir_all(&self, path: &str) -> Result<(), BoxError> {
        let (norm, scratch) = self.resolve_overlay_pair(path)?;
        if self.base.exists(&scratch) {
            self.base.remove_dir_all(&scratch)?;
        }
        let _inserted = self
            .tombstones
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(norm);
        Ok(())
    }
    fn create_dir_all(&self, path: &str) -> Result<(), BoxError> {
        let (norm, scratch) = self.resolve_overlay_pair(path)?;
        let _removed = self
            .tombstones
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&norm);
        self.base.create_dir_all(&scratch)
    }
    fn list_dir(&self, path: &str) -> Result<Vec<VfsDirEntry>, BoxError> {
        let (norm, scratch) = self.resolve_overlay_pair(path)?;
        let mut by_name: BTreeMap<String, VfsDirEntry> = BTreeMap::new();
        if self.base.exists(&norm) {
            for entry in self.base.list_dir(&norm)? {
                let _prev = by_name.insert(entry.name.clone(), entry);
            }
        }
        if self.base.exists(&scratch) {
            for entry in self.base.list_dir(&scratch)? {
                let _prev = by_name.insert(entry.name.clone(), entry);
            }
        }
        Ok(by_name.into_values().collect())
    }
    fn metadata(&self, path: &str) -> Result<VfsMetadata, BoxError> {
        let (norm, scratch) = self.resolve_overlay_pair(path)?;
        if self
            .tombstones
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&norm)
        {
            return Err(BoxError::PathNotFound { path: norm });
        }
        if self.base.exists(&scratch) {
            return self.base.metadata(&scratch);
        }
        self.base.metadata(&norm)
    }
    fn exists(&self, path: &str) -> bool {
        let Ok((norm, scratch)) = self.resolve_overlay_pair(path) else {
            return false;
        };
        if self
            .tombstones
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&norm)
        {
            return false;
        }
        self.base.exists(&scratch) || self.base.exists(&norm)
    }
    fn rename_path(&self, src: &str, dst: &str) -> Result<(), BoxError> {
        let bytes = self.read_file(src)?;
        self.write_file(dst, &bytes)?;
        self.remove_file(src)
    }
    fn touch_file(&self, path: &str, timestamp_ms: u64) -> Result<(), BoxError> {
        let (_, scratch) = self.resolve_overlay_pair(path)?;
        self.base.touch_file(&scratch, timestamp_ms)
    }
    fn http_get(&self, url: &str) -> Result<Vec<u8>, BoxError> {
        self.base.http_get(url)
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn host_root(&self) -> Option<&std::path::Path> {
        self.base.host_root()
    }
    fn register_http_route(&self, url: &str, payload: Vec<u8>) -> Result<(), BoxError> {
        self.base.register_http_route(url, payload)
    }
    fn snapshot_files(&self) -> Result<BTreeMap<String, Vec<u8>>, BoxError> {
        Self::validate_branch_id(&self.branch_id)?;
        let mut base_snap = self.base.snapshot_files()?;
        let scratch_prefix = format!("{}/", self.scratch_prefix());
        let work_dir_prefix = format!("{JJ_SCRATCH_WORK_SUBDIR}/");
        let root_prefix = self.base.root_path().trim_end_matches(PATH_SEP_CHAR);
        let mut overlay_entries = Vec::new();
        for (k, v) in &base_snap {
            if let Some(rel) = k.strip_prefix(&scratch_prefix)
                && rel != JJ_SCRATCH_WORK_SUBDIR
                && !rel.starts_with(&work_dir_prefix)
            {
                overlay_entries.push((format!("{root_prefix}/{rel}"), v.clone()));
            }
        }
        base_snap.retain(|k, _| !k.starts_with(&scratch_prefix));
        {
            let guard = self
                .tombstones
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for tomb in guard.iter() {
                base_snap.remove(tomb);
            }
        }
        base_snap.extend(overlay_entries);
        Ok(base_snap)
    }
}

#[derive(Debug, Clone)]
struct InMemoryFileRecord {
    bytes: Vec<u8>,
    modified_unix_ms: u64,
}

#[derive(Debug, Default, Clone)]
struct InMemoryState {
    files: BTreeMap<String, InMemoryFileRecord>,
    dirs: BTreeSet<String>,
    http_routes: BTreeMap<String, Vec<u8>>,
}

/// Pure-Rust in-memory [`BoxVfs`] implementation used on WebAssembly, iOS containers, and unit tests.
#[derive(Debug, Clone)]
pub struct InMemoryBoxVfs {
    root: String,
    state: std::sync::Arc<RwLock<InMemoryState>>,
}

impl Default for InMemoryBoxVfs {
    fn default() -> Self {
        Self::new(DEFAULT_ROOT_PATH)
    }
}

impl InMemoryBoxVfs {
    /// Creates a new `InMemoryBoxVfs` with `root` pre-created as a directory.
    #[must_use]
    pub fn new(root: &str) -> Self {
        let canonical_root = match normalize_vfs_path(ROOT_SLASH, root) {
            Ok(path) => path,
            Err(err) => {
                tracing::debug!("flm-box vfs: failed to normalize root '{root}': {err}");
                DEFAULT_ROOT_PATH.to_owned()
            }
        };
        let mut dirs = BTreeSet::new();
        let inserted_slash = dirs.insert(ROOT_SLASH.to_owned());
        debug_assert!(inserted_slash);
        let mut prefix = String::new();
        for segment in canonical_root.split(PATH_SEP_CHAR) {
            if !segment.is_empty() {
                prefix.push(PATH_SEP_CHAR);
                prefix.push_str(segment);
                let _inserted = dirs.insert(prefix.clone());
            }
        }
        Self {
            root: canonical_root,
            state: std::sync::Arc::new(RwLock::new(InMemoryState {
                files: BTreeMap::new(),
                dirs,
                http_routes: BTreeMap::new(),
            })),
        }
    }

    /// Registers a deterministic HTTP payload for `url` (used by `wget` and `curl` applets).
    ///
    /// # Errors
    ///
    /// Returns [`BoxError::IoError`] if the internal lock is poisoned.
    pub fn register_http_response(&self, url: &str, payload: Vec<u8>) -> Result<(), BoxError> {
        let _prev = self
            .state
            .write()
            .map_err(|err| BoxError::IoError {
                path: url.to_owned(),
                detail: format!("lock poisoned: {err}"),
            })?
            .http_routes
            .insert(url.to_owned(), payload);
        Ok(())
    }

    fn normalize_checked(&self, path: &str) -> Result<String, BoxError> {
        let normalized = normalize_vfs_path(&self.root, path)?;
        let expected_prefix = format!("{}/", self.root.trim_end_matches(PATH_SEP_CHAR));
        if normalized != self.root && !normalized.starts_with(&expected_prefix) {
            return Err(BoxError::PermissionDenied {
                path: normalized,
                reason: format!("path is outside VFS root '{}'", self.root),
            });
        }
        Ok(normalized)
    }
}

impl BoxVfs for InMemoryBoxVfs {
    fn root_path(&self) -> &str {
        &self.root
    }

    fn read_file(&self, path: &str) -> Result<Vec<u8>, BoxError> {
        let norm = self.normalize_checked(path)?;
        let bytes_opt = {
            let guard = self.state.read().map_err(|err| BoxError::IoError {
                path: norm.clone(),
                detail: format!("lock poisoned: {err}"),
            })?;
            if guard.dirs.contains(&norm) {
                return Err(BoxError::IsADirectory { path: norm });
            }
            guard.files.get(&norm).map(|rec| rec.bytes.clone())
        };
        bytes_opt.ok_or(BoxError::PathNotFound { path: norm })
    }

    fn write_file(&self, path: &str, contents: &[u8]) -> Result<(), BoxError> {
        let norm = self.normalize_checked(path)?;
        {
            let mut guard = self.state.write().map_err(|err| BoxError::IoError {
                path: norm.clone(),
                detail: format!("lock poisoned: {err}"),
            })?;
            if guard.dirs.contains(&norm) {
                return Err(BoxError::IsADirectory { path: norm });
            }
            ensure_parent_dirs(&mut guard.dirs, &norm);
            let _prev = guard.files.insert(
                norm,
                InMemoryFileRecord {
                    bytes: contents.to_vec(),
                    modified_unix_ms: current_unix_timestamp_ms(),
                },
            );
        }
        Ok(())
    }

    fn remove_file(&self, path: &str) -> Result<(), BoxError> {
        let norm = self.normalize_checked(path)?;
        let removed = {
            let mut guard = self.state.write().map_err(|err| BoxError::IoError {
                path: norm.clone(),
                detail: format!("lock poisoned: {err}"),
            })?;
            if guard.dirs.contains(&norm) {
                return Err(BoxError::IsADirectory { path: norm });
            }
            guard.files.remove(&norm)
        };
        if removed.is_none() {
            return Err(BoxError::PathNotFound { path: norm });
        }
        Ok(())
    }

    fn remove_dir_all(&self, path: &str) -> Result<(), BoxError> {
        let norm = self.normalize_checked(path)?;
        {
            let mut guard = self.state.write().map_err(|err| BoxError::IoError {
                path: norm.clone(),
                detail: format!("lock poisoned: {err}"),
            })?;
            let prefix = format!("{norm}/");
            let file_keys: Vec<String> = guard
                .files
                .keys()
                .filter(|k| **k == norm || k.starts_with(&prefix))
                .cloned()
                .collect();
            let dir_keys: Vec<String> = guard
                .dirs
                .iter()
                .filter(|k| (**k == norm && **k != self.root) || k.starts_with(&prefix))
                .cloned()
                .collect();
            if file_keys.is_empty() && dir_keys.is_empty() && !guard.dirs.contains(&norm) {
                return Err(BoxError::PathNotFound { path: norm });
            }
            for key in file_keys {
                let _removed = guard.files.remove(&key);
            }
            for key in dir_keys {
                let _removed = guard.dirs.remove(&key);
            }
        }
        Ok(())
    }

    fn create_dir_all(&self, path: &str) -> Result<(), BoxError> {
        let norm = self.normalize_checked(path)?;
        {
            let mut guard = self.state.write().map_err(|err| BoxError::IoError {
                path: norm.clone(),
                detail: format!("lock poisoned: {err}"),
            })?;
            if guard.files.contains_key(&norm) {
                return Err(BoxError::NotADirectory { path: norm });
            }
            ensure_parent_dirs(&mut guard.dirs, &norm);
            let _inserted = guard.dirs.insert(norm);
        }
        Ok(())
    }

    fn list_dir(&self, path: &str) -> Result<Vec<VfsDirEntry>, BoxError> {
        let norm = self.normalize_checked(path)?;
        let mut entries_by_name: BTreeMap<String, VfsDirEntry> = BTreeMap::new();
        {
            let guard = self.state.read().map_err(|err| BoxError::IoError {
                path: norm.clone(),
                detail: format!("lock poisoned: {err}"),
            })?;
            if guard.files.contains_key(&norm) {
                return Err(BoxError::NotADirectory { path: norm });
            }
            if !guard.dirs.contains(&norm) {
                return Err(BoxError::PathNotFound { path: norm });
            }
            let prefix = if norm == ROOT_SLASH {
                ROOT_SLASH.to_owned()
            } else {
                format!("{norm}/")
            };
            for dir_path in &guard.dirs {
                if let Some(rest) = dir_path.strip_prefix(&prefix)
                    && !rest.is_empty()
                    && !rest.contains(PATH_SEP_CHAR)
                {
                    let _prev = entries_by_name.insert(
                        rest.to_owned(),
                        VfsDirEntry {
                            name: rest.to_owned(),
                            path: dir_path.clone(),
                            kind: VfsNodeKind::Directory,
                            size_bytes: 0,
                        },
                    );
                }
            }
            for (file_path, rec) in &guard.files {
                if let Some(rest) = file_path.strip_prefix(&prefix)
                    && !rest.is_empty()
                    && !rest.contains(PATH_SEP_CHAR)
                {
                    let _prev = entries_by_name.insert(
                        rest.to_owned(),
                        VfsDirEntry {
                            name: rest.to_owned(),
                            path: file_path.clone(),
                            kind: VfsNodeKind::File,
                            size_bytes: rec.bytes.len() as u64,
                        },
                    );
                }
            }
        }
        Ok(entries_by_name.into_values().collect())
    }

    fn metadata(&self, path: &str) -> Result<VfsMetadata, BoxError> {
        let norm = self.normalize_checked(path)?;
        let found = {
            let guard = self.state.read().map_err(|err| BoxError::IoError {
                path: norm.clone(),
                detail: format!("lock poisoned: {err}"),
            })?;
            if let Some(rec) = guard.files.get(&norm) {
                Some(VfsMetadata {
                    path: norm.clone(),
                    kind: VfsNodeKind::File,
                    size_bytes: rec.bytes.len() as u64,
                    modified_unix_ms: rec.modified_unix_ms,
                })
            } else if guard.dirs.contains(&norm) {
                Some(VfsMetadata {
                    path: norm.clone(),
                    kind: VfsNodeKind::Directory,
                    size_bytes: 0,
                    modified_unix_ms: current_unix_timestamp_ms(),
                })
            } else {
                None
            }
        };
        found.ok_or(BoxError::PathNotFound { path: norm })
    }

    fn exists(&self, path: &str) -> bool {
        let Ok(norm) = self.normalize_checked(path) else {
            return false;
        };
        let Ok(guard) = self.state.read() else {
            return false;
        };
        guard.files.contains_key(&norm) || guard.dirs.contains(&norm)
    }

    fn rename_path(&self, src: &str, dst: &str) -> Result<(), BoxError> {
        let norm_src = self.normalize_checked(src)?;
        let norm_dst = self.normalize_checked(dst)?;
        let moved = {
            let mut guard = self.state.write().map_err(|err| BoxError::IoError {
                path: norm_src.clone(),
                detail: format!("lock poisoned: {err}"),
            })?;
            if let Some(rec) = guard.files.remove(&norm_src) {
                ensure_parent_dirs(&mut guard.dirs, &norm_dst);
                let _prev = guard.files.insert(norm_dst, rec);
                true
            } else {
                false
            }
        };
        if moved {
            Ok(())
        } else {
            Err(BoxError::PathNotFound { path: norm_src })
        }
    }

    fn touch_file(&self, path: &str, timestamp_ms: u64) -> Result<(), BoxError> {
        let norm = self.normalize_checked(path)?;
        {
            let mut guard = self.state.write().map_err(|err| BoxError::IoError {
                path: norm.clone(),
                detail: format!("lock poisoned: {err}"),
            })?;
            if guard.dirs.contains(&norm) {
                return Err(BoxError::IsADirectory { path: norm });
            }
            ensure_parent_dirs(&mut guard.dirs, &norm);
            if let Some(existing) = guard.files.get_mut(&norm) {
                existing.modified_unix_ms = timestamp_ms;
            } else {
                let _prev = guard.files.insert(
                    norm,
                    InMemoryFileRecord {
                        bytes: Vec::new(),
                        modified_unix_ms: timestamp_ms,
                    },
                );
            }
        }
        Ok(())
    }

    fn http_get(&self, url: &str) -> Result<Vec<u8>, BoxError> {
        let payload = self
            .state
            .read()
            .map_err(|err| BoxError::IoError {
                path: url.to_owned(),
                detail: format!("lock poisoned: {err}"),
            })?
            .http_routes
            .get(url)
            .cloned();
        if let Some(bytes) = payload {
            return Ok(bytes);
        }
        let trimmed = url.trim();
        let after_scheme = trimmed
            .strip_prefix("http://127.0.0.1")
            .or_else(|| trimmed.strip_prefix("http://localhost"));
        if let Some(rest) = after_scheme
            && (rest.is_empty() || rest.starts_with(':') || rest.starts_with('/'))
        {
            let rel_raw = match rest.find('/') {
                Some(idx) => &rest[idx + 1..],
                None => "",
            };
            let rel_clean = rel_raw
                .split(['?', '#'])
                .next()
                .unwrap_or("")
                .trim_matches('/');
            let rel_target = if rel_clean.is_empty() {
                "index.html"
            } else {
                rel_clean
            };
            match normalize_vfs_path(&self.root, rel_target) {
                Ok(vfs_path) => match self.read_file(&vfs_path) {
                    Ok(bytes) => return Ok(bytes),
                    Err(err) => {
                        tracing::trace!(error = %err, "no VFS file at loopback HTTP path");
                    }
                },
                Err(err) => {
                    tracing::trace!(error = %err, "invalid loopback HTTP VFS path");
                }
            }
        }
        Err(BoxError::HttpError {
            url: url.to_owned(),
            reason: "no registered HTTP route in sandboxed BoxVfs".to_owned(),
        })
    }

    fn register_http_route(&self, url: &str, payload: Vec<u8>) -> Result<(), BoxError> {
        self.register_http_response(url, payload)
    }

    fn snapshot_files(&self) -> Result<BTreeMap<String, Vec<u8>>, BoxError> {
        let mut snapshot = BTreeMap::new();
        {
            let guard = self.state.read().map_err(|err| BoxError::IoError {
                path: self.root.clone(),
                detail: format!("lock poisoned: {err}"),
            })?;
            for (path, rec) in &guard.files {
                let _prev = snapshot.insert(path.clone(), rec.bytes.clone());
            }
        }
        Ok(snapshot)
    }
}

fn ensure_parent_dirs(dirs: &mut BTreeSet<String>, canonical_file_path: &str) {
    let _root = dirs.insert(ROOT_SLASH.to_owned());
    let mut prefix = String::new();
    let segments: Vec<&str> = canonical_file_path
        .split(PATH_SEP_CHAR)
        .filter(|s| !s.is_empty())
        .collect();
    if segments.len() <= 1 {
        return;
    }
    let parent_count = segments.len().saturating_sub(1);
    for segment in segments.into_iter().take(parent_count) {
        prefix.push(PATH_SEP_CHAR);
        prefix.push_str(segment);
        let _inserted = dirs.insert(prefix.clone());
    }
}

#[cfg(not(target_arch = "wasm32"))]
const MAX_VFS_HTTP_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
const fn is_ssrf_blocked_ipv4(ip: std::net::Ipv4Addr) -> bool {
    let octets = ip.octets();
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_documentation()
        || ip.is_multicast()
        || ip.is_unspecified()
        || octets[0] == 0
        || (octets[0] == 100 && (octets[1] & 0xC0) == 64)
        || (octets[0] == 192 && octets[1] == 0 && octets[2] == 0)
        || (octets[0] == 198 && (octets[1] & 0xFE) == 18)
}

#[cfg(not(target_arch = "wasm32"))]
const fn is_ssrf_blocked_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => is_ssrf_blocked_ipv4(v4),
        std::net::IpAddr::V6(v6) => {
            if let Some(mapped_v4) = v6.to_ipv4_mapped() {
                return is_ssrf_blocked_ipv4(mapped_v4);
            }
            let segments = v6.segments();
            let is_nat64_well_known = segments[0] == 0x0064
                && segments[1] == 0xff9b
                && segments[2] == 0
                && segments[3] == 0
                && segments[4] == 0
                && segments[5] == 0;
            let is_nat64_local =
                segments[0] == 0x0064 && segments[1] == 0xff9b && segments[2] == 0x0001;
            let is_siit_v4_translated = segments[0] == 0
                && segments[1] == 0
                && segments[2] == 0
                && segments[3] == 0
                && segments[4] == 0xffff
                && segments[5] == 0;
            let is_v4_compat = segments[0] == 0
                && segments[1] == 0
                && segments[2] == 0
                && segments[3] == 0
                && segments[4] == 0
                && segments[5] == 0;
            let is_doc_or_teredo =
                segments[0] == 0x2001 && (segments[1] == 0x0db8 || segments[1] == 0x0000);
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || is_nat64_well_known
                || is_nat64_local
                || is_siit_v4_translated
                || is_v4_compat
                || is_doc_or_teredo
                || (segments[0] & 0xFE00) == 0xFC00
                || (segments[0] & 0xFFC0) == 0xFE80
                || (segments[0] & 0xFFC0) == 0xFEC0
                || segments[0] == 0x2002
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn perform_tcp_http_get(url: &str) -> Result<Vec<u8>, BoxError> {
    use std::{
        io::{Read as _, Write as _},
        net::{TcpStream, ToSocketAddrs as _},
        time::Duration,
    };

    let trimmed = url.trim();
    if trimmed
        .chars()
        .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return Err(BoxError::HttpError {
            url: url.to_owned(),
            reason: "URL contains invalid control or CRLF characters".to_owned(),
        });
    }
    if trimmed
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
    {
        return Err(BoxError::HttpError {
            url: url.to_owned(),
            reason: "HTTPS/TLS URLs are not supported over raw OsBoxVfs TCP; refusing plaintext HTTP downgrade".to_owned(),
        });
    }
    let Some(without_scheme) = (if trimmed
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"))
    {
        trimmed.get(7..)
    } else {
        None
    }) else {
        return Err(BoxError::HttpError {
            url: url.to_owned(),
            reason: "expected explicit http:// URL scheme".to_owned(),
        });
    };
    let without_fragment = without_scheme.split('#').next().unwrap_or(without_scheme);
    let (authority, raw_path_or_query) = match without_fragment.find(['/', '?']) {
        Some(sep_idx) => (
            without_fragment.get(..sep_idx).unwrap_or(""),
            without_fragment.get(sep_idx..).unwrap_or("/"),
        ),
        None => (without_fragment, "/"),
    };
    let path = if raw_path_or_query.starts_with('?') {
        format!("/{raw_path_or_query}")
    } else {
        raw_path_or_query.to_owned()
    };
    if authority.trim().is_empty() || authority.contains('@') || authority.contains('\\') {
        return Err(BoxError::HttpError {
            url: url.to_owned(),
            reason: "missing or invalid host authority in URL".to_owned(),
        });
    }
    let host_only = if let Some(rest) = authority.strip_prefix('[') {
        rest.split_once(']').map_or(rest, |(ip, _)| ip)
    } else {
        authority.rsplit_once(':').map_or(authority, |(h, _)| h)
    };
    if host_only.eq_ignore_ascii_case("localhost")
        || host_only.to_ascii_lowercase().ends_with(".localhost")
    {
        return Err(BoxError::HttpError {
            url: url.to_owned(),
            reason: "SSRF blocked: loopback/localhost host is forbidden".to_owned(),
        });
    }
    let addr_spec = if authority.starts_with('[') {
        if authority.contains("]:") {
            authority.to_owned()
        } else {
            format!("{authority}:80")
        }
    } else if authority.contains(':') {
        authority.to_owned()
    } else {
        format!("{authority}:80")
    };
    let resolved_addrs: Vec<std::net::SocketAddr> = addr_spec
        .to_socket_addrs()
        .map_err(|err| BoxError::HttpError {
            url: url.to_owned(),
            reason: format!("failed resolving '{addr_spec}': {err}"),
        })?
        .collect();
    let Some(&sock_addr) = resolved_addrs.first() else {
        return Err(BoxError::HttpError {
            url: url.to_owned(),
            reason: format!("no socket address resolved for '{addr_spec}'"),
        });
    };
    for candidate in &resolved_addrs {
        if is_ssrf_blocked_ip(candidate.ip()) {
            return Err(BoxError::HttpError {
                url: url.to_owned(),
                reason: format!(
                    "SSRF blocked: resolved private/loopback/link-local address {}",
                    candidate.ip()
                ),
            });
        }
    }
    let mut stream =
        TcpStream::connect_timeout(&sock_addr, Duration::from_secs(5)).map_err(|err| {
            BoxError::HttpError {
                url: url.to_owned(),
                reason: format!("TCP connect to {sock_addr} failed: {err}"),
            }
        })?;
    if let Err(err) = stream.set_read_timeout(Some(Duration::from_secs(5))) {
        tracing::debug!(?err, "failed to set TCP read timeout in OsBoxVfs::http_get");
    }
    if let Err(err) = stream.set_write_timeout(Some(Duration::from_secs(5))) {
        tracing::debug!(
            ?err,
            "failed to set TCP write timeout in OsBoxVfs::http_get"
        );
    }
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\nUser-Agent: flm-box/1.0\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|err| BoxError::HttpError {
            url: url.to_owned(),
            reason: format!("failed writing HTTP GET request: {err}"),
        })?;
    let mut raw_resp = Vec::new();
    let max_read = (MAX_VFS_HTTP_RESPONSE_BYTES as u64).saturating_add(1);
    (&mut stream)
        .take(max_read)
        .read_to_end(&mut raw_resp)
        .map_err(|err| BoxError::HttpError {
            url: url.to_owned(),
            reason: format!("failed reading HTTP GET response: {err}"),
        })?;
    if raw_resp.len() > MAX_VFS_HTTP_RESPONSE_BYTES {
        return Err(BoxError::HttpError {
            url: url.to_owned(),
            reason: format!(
                "HTTP response exceeded maximum size of {MAX_VFS_HTTP_RESPONSE_BYTES} bytes"
            ),
        });
    }
    parse_http_response_bytes(url, &raw_resp)
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_http_response_bytes(url: &str, raw_resp: &[u8]) -> Result<Vec<u8>, BoxError> {
    let body_offset = raw_resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|pos| pos + 4)
        .or_else(|| {
            raw_resp
                .windows(2)
                .position(|w| w == b"\n\n")
                .map(|pos| pos + 2)
        });
    let Some(offset) = body_offset else {
        return Err(BoxError::HttpError {
            url: url.to_owned(),
            reason: "malformed HTTP response missing header terminator".to_owned(),
        });
    };
    let header_bytes = raw_resp.get(..offset).unwrap_or(&[]);
    let header_str = String::from_utf8_lossy(header_bytes);
    let first_line = header_str.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let proto_ok = parts.next().is_some_and(|p| p.starts_with("HTTP/"));
    let status_ok = matches!(parts.next(), Some("200" | "201" | "204"));
    if !proto_ok || !status_ok {
        return Err(BoxError::HttpError {
            url: url.to_owned(),
            reason: format!("unexpected HTTP status line: '{first_line}'"),
        });
    }
    Ok(raw_resp.get(offset..).map_or_else(Vec::new, <[u8]>::to_vec))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn http_status_parser_rejects_non_2xx_even_when_reason_phrase_contains_200() {
        let spoofed = b"HTTP/1.1 404 Not Found 200\r\nContent-Length: 4\r\n\r\nbody";
        let err = parse_http_response_bytes("http://93.184.216.34/", spoofed)
            .expect_err("404 with ' 200' in reason phrase must fail");
        assert!(err.to_string().contains("404"));

        let ok = parse_http_response_bytes(
            "http://93.184.216.34/",
            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nhi",
        )
        .expect("genuine 200 OK must succeed");
        assert_eq!(ok, b"hi");
    }

    #[test]
    fn snapshot_files_retains_root_files_starting_with_work_while_skipping_work_subdir() {
        let base = std::sync::Arc::new(InMemoryBoxVfs::new("/workspace"));
        let dyn_base: std::sync::Arc<dyn BoxVfs> = base.clone();
        let overlay = BranchOverlayVfs::try_new(dyn_base, "branch-work-prefix").expect("branch");
        overlay
            .write_file("/workspace/worker.rs", b"pub struct Worker;\n")
            .expect("write worker.rs");
        overlay
            .write_file("/workspace/workflow.yml", b"on: push\n")
            .expect("write workflow.yml");
        base.write_file(
            "/workspace/.jj/scratch/branches/branch-work-prefix/work/copied.rs",
            b"worktree_copy",
        )
        .expect("write worktree copy");
        let snap = overlay.snapshot_files().expect("snapshot_files");
        assert!(snap.contains_key("/workspace/worker.rs"));
        assert!(snap.contains_key("/workspace/workflow.yml"));
        assert!(!snap.keys().any(|k| k.contains("copied.rs")));
    }
}
