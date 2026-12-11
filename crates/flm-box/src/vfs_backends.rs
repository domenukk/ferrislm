//! Platform-specific [`BoxVfs`] implementations (`OsBoxVfs`, `BrowserLocalDirVfs`, `IosSecurityScopedVfs`).

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::RwLock,
};

use crate::vfs::{
    BoxError, BoxVfs, DEFAULT_ROOT_PATH, InMemoryBoxVfs, ROOT_SLASH, VfsDirEntry, VfsMetadata,
    VfsSnapshotEntry, normalize_vfs_path,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::vfs::{
    PATH_SEP_CHAR, VfsNodeKind, is_windows_drive_prefix, strip_windows_verbatim_prefix,
};

#[cfg(not(target_arch = "wasm32"))]
fn normalize_host_root_path(host_root: &str) -> PathBuf {
    let clean = strip_windows_verbatim_prefix(host_root);
    if is_windows_drive_prefix(clean) {
        let without_leading = clean.trim_start_matches(['/', '\\']);
        if without_leading.len() == 2 {
            return PathBuf::from(format!("{without_leading}/"));
        }
        return PathBuf::from(without_leading);
    }
    PathBuf::from(clean)
}

/// Host OS filesystem-backed [`BoxVfs`] for Desktop and Android (`OsBoxVfs`).
#[derive(Debug, Clone)]
pub struct OsBoxVfs {
    virtual_root: String,
    #[cfg(not(target_arch = "wasm32"))]
    host_root: PathBuf,
    #[cfg(not(target_arch = "wasm32"))]
    snapshot_cache: crate::vfs_snapshot::HostSnapshotCache,
    fallback_memory: InMemoryBoxVfs,
}

impl OsBoxVfs {
    /// Creates an `OsBoxVfs` rooted at `host_root` (mapped to `DEFAULT_ROOT_PATH` in VFS space).
    #[must_use]
    pub fn new(host_root: &str) -> Self {
        Self::with_virtual_root(host_root, DEFAULT_ROOT_PATH)
    }

    /// Creates an `OsBoxVfs` mapping `virtual_root` in VFS coordinates to `host_root` on the host OS.
    #[must_use]
    pub fn with_virtual_root(host_root: &str, virtual_root: &str) -> Self {
        let clean_virtual = match normalize_vfs_path(ROOT_SLASH, virtual_root) {
            Ok(path) => path,
            Err(err) => {
                tracing::debug!(
                    "flm-box vfs_backends: failed to normalize virtual root '{virtual_root}': {err}"
                );
                DEFAULT_ROOT_PATH.to_owned()
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                virtual_root: clean_virtual.clone(),
                host_root: normalize_host_root_path(host_root),
                snapshot_cache: crate::vfs_snapshot::HostSnapshotCache::default(),
                fallback_memory: InMemoryBoxVfs::new(&clean_virtual),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            tracing::trace!(host_root, "OsBoxVfs running in wasm32 in-memory mode");
            Self {
                virtual_root: clean_virtual.clone(),
                fallback_memory: InMemoryBoxVfs::new(&clean_virtual),
            }
        }
    }

    /// Registers a mock/virtual HTTP response for `wget` and `curl` invocations on this `OsBoxVfs`.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if the internal registry lock fails.
    pub fn register_http_response(&self, url: &str, payload: Vec<u8>) -> Result<(), BoxError> {
        self.fallback_memory.register_http_response(url, payload)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn resolve_host_path_unchecked(&self, vfs_path: &str) -> Result<(String, PathBuf), BoxError> {
        let norm = normalize_vfs_path(&self.virtual_root, vfs_path)?;
        let root_trimmed = self.virtual_root.trim_end_matches(PATH_SEP_CHAR);
        let relative = if norm == self.virtual_root {
            ""
        } else if let Some(stripped) = norm.strip_prefix(&format!("{root_trimmed}/")) {
            stripped
        } else {
            return Err(BoxError::PermissionDenied {
                path: norm,
                reason: format!("path escapes OsBoxVfs virtual root '{}'", self.virtual_root),
            });
        };
        let joined = if relative.is_empty() {
            #[cfg(target_os = "windows")]
            if self.host_root == Path::new(ROOT_SLASH) {
                PathBuf::from("C:/")
            } else {
                self.host_root.clone()
            }
            #[cfg(not(target_os = "windows"))]
            {
                self.host_root.clone()
            }
        } else if self.virtual_root == ROOT_SLASH && is_windows_drive_prefix(relative) {
            if relative.len() == 2 {
                PathBuf::from(format!("{relative}/"))
            } else {
                PathBuf::from(relative)
            }
        } else {
            self.host_root.join(relative)
        };
        Ok((norm, joined))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn resolve_host_path(&self, vfs_path: &str) -> Result<(String, PathBuf), BoxError> {
        let (norm, joined) = self.resolve_host_path_unchecked(vfs_path)?;
        self.verify_host_containment(&norm, &joined)?;
        Ok((norm, joined))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn canonicalize_with_nonexistent_tail(target: &Path) -> PathBuf {
        let mut suffix = Vec::new();
        let mut cur: Option<&Path> = Some(target);
        while let Some(p) = cur {
            match p.canonicalize() {
                Ok(canon) => {
                    let mut out = canon;
                    for seg in suffix.into_iter().rev() {
                        out.push(seg);
                    }
                    return out;
                }
                Err(err) => {
                    tracing::trace!(error = %err, path = %p.display(), "ancestor not yet present on host");
                }
            }
            if let Some(name) = p.file_name() {
                suffix.push(name.to_os_string());
                cur = p.parent();
            } else {
                break;
            }
        }
        target.to_path_buf()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn verify_host_containment(&self, norm: &str, host_path: &Path) -> Result<(), BoxError> {
        let canon_root = Self::canonicalize_with_nonexistent_tail(&self.host_root);
        let mut cur: Option<&Path> = Some(host_path);
        while let Some(p) = cur {
            match std::fs::symlink_metadata(p) {
                Ok(sym_meta) => match p.canonicalize() {
                    Ok(canon_p) => {
                        if !canon_p.starts_with(&canon_root) {
                            return Err(BoxError::PermissionDenied {
                                path: norm.to_owned(),
                                reason: format!(
                                    "symlink escapes OsBoxVfs host root '{}'",
                                    self.host_root.display()
                                ),
                            });
                        }
                        break;
                    }
                    Err(err) if sym_meta.file_type().is_symlink() => {
                        tracing::debug!(error = %err, path = %p.display(), "dangling symlink blocked in OsBoxVfs");
                        return Err(BoxError::PermissionDenied {
                            path: norm.to_owned(),
                            reason: format!(
                                "dangling symlink '{}' is not permitted in OsBoxVfs '{}'",
                                p.display(),
                                self.host_root.display()
                            ),
                        });
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => {
                        tracing::debug!(error = %err, path = %p.display(), "canonicalize failed during OsBoxVfs containment check");
                        return Err(BoxError::PermissionDenied {
                            path: norm.to_owned(),
                            reason: format!(
                                "cannot verify containment of '{}' inside OsBoxVfs '{}': {err}",
                                p.display(),
                                self.host_root.display()
                            ),
                        });
                    }
                },
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    tracing::debug!(error = %err, path = %p.display(), "symlink_metadata failed during OsBoxVfs containment check");
                    return Err(BoxError::PermissionDenied {
                        path: norm.to_owned(),
                        reason: format!(
                            "cannot inspect metadata for '{}' inside OsBoxVfs '{}': {err}",
                            p.display(),
                            self.host_root.display()
                        ),
                    });
                }
            }
            if p == self.host_root {
                break;
            }
            cur = p.parent();
        }
        let resolved_candidate = Self::canonicalize_with_nonexistent_tail(host_path);
        if !resolved_candidate.starts_with(&canon_root) {
            return Err(BoxError::PermissionDenied {
                path: norm.to_owned(),
                reason: format!(
                    "resolved path '{}' escapes OsBoxVfs host root '{}'",
                    resolved_candidate.display(),
                    self.host_root.display()
                ),
            });
        }
        Ok(())
    }
}

impl BoxVfs for OsBoxVfs {
    fn root_path(&self) -> &str {
        &self.virtual_root
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn host_root(&self) -> Option<&Path> {
        Some(&self.host_root)
    }

    fn register_http_route(&self, url: &str, payload: Vec<u8>) -> Result<(), BoxError> {
        self.register_http_response(url, payload)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn is_symlink(&self, path: &str) -> bool {
        let Ok((_, host_path)) = self.resolve_host_path_unchecked(path) else {
            return false;
        };
        std::fs::symlink_metadata(&host_path).is_ok_and(|m| m.file_type().is_symlink())
    }

    fn read_file(&self, path: &str) -> Result<Vec<u8>, BoxError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.read_file(path)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (norm, host_path) = self.resolve_host_path(path)?;
            if host_path.is_dir() {
                return Err(BoxError::IsADirectory { path: norm });
            }
            if !host_path.exists() {
                return Err(BoxError::PathNotFound { path: norm });
            }
            std::fs::read(&host_path).map_err(|err| BoxError::IoError {
                path: norm,
                detail: err.to_string(),
            })
        }
    }

    fn write_file(&self, path: &str, contents: &[u8]) -> Result<(), BoxError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.write_file(path, contents)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (norm, host_path) = self.resolve_host_path(path)?;
            if host_path.is_dir() {
                return Err(BoxError::IsADirectory { path: norm });
            }
            if let Some(parent) = host_path.parent() {
                std::fs::create_dir_all(parent).map_err(|err| BoxError::IoError {
                    path: norm.clone(),
                    detail: err.to_string(),
                })?;
            }
            self.snapshot_cache.invalidate_path(&host_path);
            std::fs::write(&host_path, contents).map_err(|err| BoxError::IoError {
                path: norm,
                detail: err.to_string(),
            })
        }
    }

    fn remove_file(&self, path: &str) -> Result<(), BoxError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.remove_file(path)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (norm, host_path) = self.resolve_host_path(path)?;
            if host_path.is_dir() {
                return Err(BoxError::IsADirectory { path: norm });
            }
            if !host_path.exists() {
                return Err(BoxError::PathNotFound { path: norm });
            }
            self.snapshot_cache.invalidate_path(&host_path);
            std::fs::remove_file(&host_path).map_err(|err| BoxError::IoError {
                path: norm,
                detail: err.to_string(),
            })
        }
    }

    fn remove_dir_all(&self, path: &str) -> Result<(), BoxError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.remove_dir_all(path)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (norm, host_path) = self.resolve_host_path(path)?;
            if !host_path.exists() {
                return Err(BoxError::PathNotFound { path: norm });
            }
            if host_path.is_file() {
                self.snapshot_cache.invalidate_path(&host_path);
                return std::fs::remove_file(&host_path).map_err(|err| BoxError::IoError {
                    path: norm,
                    detail: err.to_string(),
                });
            }
            self.snapshot_cache.clear();
            std::fs::remove_dir_all(&host_path).map_err(|err| BoxError::IoError {
                path: norm,
                detail: err.to_string(),
            })
        }
    }

    fn create_dir_all(&self, path: &str) -> Result<(), BoxError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.create_dir_all(path)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (norm, host_path) = self.resolve_host_path(path)?;
            if host_path.is_file() {
                return Err(BoxError::NotADirectory { path: norm });
            }
            std::fs::create_dir_all(&host_path).map_err(|err| BoxError::IoError {
                path: norm,
                detail: err.to_string(),
            })
        }
    }

    fn list_dir(&self, path: &str) -> Result<Vec<VfsDirEntry>, BoxError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.list_dir(path)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (norm, host_path) = self.resolve_host_path(path)?;
            if !host_path.exists() {
                return Err(BoxError::PathNotFound { path: norm });
            }
            if !host_path.is_dir() {
                return Err(BoxError::NotADirectory { path: norm });
            }
            let read_dir = std::fs::read_dir(&host_path).map_err(|err| BoxError::IoError {
                path: norm.clone(),
                detail: err.to_string(),
            })?;
            let mut entries = Vec::new();
            for item in read_dir {
                let entry = item.map_err(|err| BoxError::IoError {
                    path: norm.clone(),
                    detail: err.to_string(),
                })?;
                let name = entry.file_name().to_string_lossy().into_owned();
                let child_vfs = normalize_vfs_path(&norm, &name)?;
                let meta = entry.metadata().map_err(|err| BoxError::IoError {
                    path: child_vfs.clone(),
                    detail: err.to_string(),
                })?;
                entries.push(VfsDirEntry {
                    name,
                    path: child_vfs,
                    kind: if meta.is_dir() {
                        VfsNodeKind::Directory
                    } else {
                        VfsNodeKind::File
                    },
                    size_bytes: if meta.is_dir() { 0 } else { meta.len() },
                });
            }
            entries.sort_by(|a, b| a.name.cmp(&b.name));
            Ok(entries)
        }
    }

    fn metadata(&self, path: &str) -> Result<VfsMetadata, BoxError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.metadata(path)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (norm, host_path) = self.resolve_host_path(path)?;
            let meta = match std::fs::metadata(&host_path) {
                Ok(m) => m,
                Err(io_err) => {
                    tracing::debug!(
                        "flm-box vfs_backends: metadata failed for '{}': {io_err}",
                        host_path.display()
                    );
                    return Err(BoxError::PathNotFound { path: norm });
                }
            };
            let modified_unix_ms = match meta.modified() {
                Ok(t) => match t.duration_since(std::time::UNIX_EPOCH) {
                    Ok(d) => d
                        .as_secs()
                        .saturating_mul(crate::vfs::MS_PER_SECOND)
                        .saturating_add(u64::from(d.subsec_millis())),
                    Err(err) => {
                        tracing::debug!("pre-epoch mtime on '{}': {err}", host_path.display());
                        crate::vfs::current_unix_timestamp_ms()
                    }
                },
                Err(err) => {
                    tracing::debug!("mtime unavailable on '{}': {err}", host_path.display());
                    crate::vfs::current_unix_timestamp_ms()
                }
            };
            Ok(VfsMetadata {
                path: norm,
                kind: if meta.is_dir() {
                    VfsNodeKind::Directory
                } else {
                    VfsNodeKind::File
                },
                size_bytes: if meta.is_dir() { 0 } else { meta.len() },
                modified_unix_ms,
            })
        }
    }

    fn exists(&self, path: &str) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.exists(path)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.resolve_host_path(path)
                .is_ok_and(|(_, hp)| hp.exists())
        }
    }

    fn rename_path(&self, src: &str, dst: &str) -> Result<(), BoxError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.rename_path(src, dst)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (norm_src, host_src) = self.resolve_host_path(src)?;
            let (norm_dst, host_dst) = self.resolve_host_path(dst)?;
            if !host_src.exists() {
                return Err(BoxError::PathNotFound { path: norm_src });
            }
            if let Some(parent) = host_dst.parent() {
                std::fs::create_dir_all(parent).map_err(|err| BoxError::IoError {
                    path: norm_dst.clone(),
                    detail: err.to_string(),
                })?;
            }
            self.snapshot_cache.clear();
            std::fs::rename(&host_src, &host_dst).map_err(|err| BoxError::IoError {
                path: norm_dst,
                detail: err.to_string(),
            })
        }
    }

    fn touch_file(&self, path: &str, timestamp_ms: u64) -> Result<(), BoxError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.touch_file(path, timestamp_ms)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            tracing::trace!(timestamp_ms, "OsBoxVfs::touch_file");
            let (norm, host_path) = self.resolve_host_path(path)?;
            if host_path.is_dir() {
                return Err(BoxError::IsADirectory { path: norm });
            }
            self.snapshot_cache.invalidate_path(&host_path);
            if !host_path.exists() {
                self.write_file(path, &[])?;
            }
            Ok(())
        }
    }

    fn http_get(&self, url: &str) -> Result<Vec<u8>, BoxError> {
        match self.fallback_memory.http_get(url) {
            Ok(mocked) => return Ok(mocked),
            Err(err) => tracing::trace!(error = %err, "url not registered in fallback_memory"),
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            crate::vfs::perform_tcp_http_get(url)
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.http_get(url)
        }
    }

    fn snapshot_files(&self) -> Result<BTreeMap<String, Vec<u8>>, BoxError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.snapshot_files()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut out = BTreeMap::new();
            crate::vfs_snapshot::collect_host_files_ignoring(
                &self.host_root,
                &self.virtual_root,
                &self.snapshot_cache,
                &mut out,
            )?;
            Ok(out)
        }
    }

    fn snapshot_entries(&self) -> Result<BTreeMap<String, VfsSnapshotEntry>, BoxError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.fallback_memory.snapshot_entries()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut out = BTreeMap::new();
            crate::vfs_snapshot::collect_host_entries_ignoring(
                &self.host_root,
                &self.virtual_root,
                &self.snapshot_cache,
                &mut out,
            )?;
            Ok(out)
        }
    }
}

/// Browser Local Directory VFS (`window.showDirectoryPicker` / `FileSystemDirectoryHandle` + OPFS).
#[derive(Debug)]
pub struct BrowserLocalDirVfs {
    directory_handle_label: String,
    inner: InMemoryBoxVfs,
    dirty_files: RwLock<BTreeSet<String>>,
    deleted_files: RwLock<BTreeSet<String>>,
}

impl BrowserLocalDirVfs {
    /// Creates a new `BrowserLocalDirVfs` bound to `directory_handle_label` and `virtual_root`.
    #[must_use]
    pub fn new(directory_handle_label: &str, virtual_root: &str) -> Self {
        Self {
            directory_handle_label: directory_handle_label.to_owned(),
            inner: InMemoryBoxVfs::new(virtual_root),
            dirty_files: RwLock::new(BTreeSet::new()),
            deleted_files: RwLock::new(BTreeSet::new()),
        }
    }

    /// Returns the `FileSystemDirectoryHandle` display label.
    #[must_use]
    pub fn directory_handle_label(&self) -> &str {
        &self.directory_handle_label
    }

    /// Returns the sorted list of canonical VFS paths modified since the last host flush.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError::IoError`] if the dirty-tracking lock is poisoned.
    pub fn dirty_paths(&self) -> Result<Vec<String>, BoxError> {
        let list = self
            .dirty_files
            .read()
            .map_err(|err| BoxError::IoError {
                path: self.inner.root_path().to_owned(),
                detail: format!("dirty lock poisoned: {err}"),
            })?
            .iter()
            .cloned()
            .collect();
        Ok(list)
    }

    /// Returns the sorted list of canonical VFS paths deleted since the last host flush.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError::IoError`] if the deleted-tracking lock is poisoned.
    pub fn deleted_paths(&self) -> Result<Vec<String>, BoxError> {
        let list = self
            .deleted_files
            .read()
            .map_err(|err| BoxError::IoError {
                path: self.inner.root_path().to_owned(),
                detail: format!("deleted lock poisoned: {err}"),
            })?
            .iter()
            .cloned()
            .collect();
        Ok(list)
    }

    /// Clears the pending dirty and deleted queues once the Web Worker has flushed changes to OPFS.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError::IoError`] if the tracking locks are poisoned.
    pub fn mark_flushed(&self) -> Result<(), BoxError> {
        self.dirty_files
            .write()
            .map_err(|err| BoxError::IoError {
                path: self.inner.root_path().to_owned(),
                detail: format!("dirty lock poisoned: {err}"),
            })?
            .clear();
        self.deleted_files
            .write()
            .map_err(|err| BoxError::IoError {
                path: self.inner.root_path().to_owned(),
                detail: format!("deleted lock poisoned: {err}"),
            })?
            .clear();
        Ok(())
    }

    fn record_dirty(&self, path: &str) -> Result<(), BoxError> {
        self.record_mutation(path, true)
    }

    fn record_deleted(&self, path: &str) -> Result<(), BoxError> {
        self.record_mutation(path, false)
    }

    fn record_mutation(&self, path: &str, is_dirty: bool) -> Result<(), BoxError> {
        let norm = normalize_vfs_path(self.inner.root_path(), path)?;
        let (insert_set, remove_set) = if is_dirty {
            (&self.dirty_files, &self.deleted_files)
        } else {
            (&self.deleted_files, &self.dirty_files)
        };
        let _inserted = insert_set
            .write()
            .map_err(|err| BoxError::IoError {
                path: norm.clone(),
                detail: format!("lock poisoned: {err}"),
            })?
            .insert(norm.clone());
        let _removed = remove_set
            .write()
            .map_err(|err| BoxError::IoError {
                path: norm.clone(),
                detail: format!("lock poisoned: {err}"),
            })?
            .remove(&norm);
        Ok(())
    }
}

impl BoxVfs for BrowserLocalDirVfs {
    fn root_path(&self) -> &str {
        self.inner.root_path()
    }

    fn read_file(&self, path: &str) -> Result<Vec<u8>, BoxError> {
        self.inner.read_file(path)
    }

    fn write_file(&self, path: &str, contents: &[u8]) -> Result<(), BoxError> {
        self.inner.write_file(path, contents)?;
        self.record_dirty(path)
    }

    fn remove_file(&self, path: &str) -> Result<(), BoxError> {
        self.inner.remove_file(path)?;
        self.record_deleted(path)
    }

    fn remove_dir_all(&self, path: &str) -> Result<(), BoxError> {
        self.inner.remove_dir_all(path)
    }

    fn create_dir_all(&self, path: &str) -> Result<(), BoxError> {
        self.inner.create_dir_all(path)
    }

    fn list_dir(&self, path: &str) -> Result<Vec<VfsDirEntry>, BoxError> {
        self.inner.list_dir(path)
    }

    fn metadata(&self, path: &str) -> Result<VfsMetadata, BoxError> {
        self.inner.metadata(path)
    }

    fn exists(&self, path: &str) -> bool {
        self.inner.exists(path)
    }

    fn rename_path(&self, src: &str, dst: &str) -> Result<(), BoxError> {
        self.inner.rename_path(src, dst)?;
        self.record_deleted(src)?;
        self.record_dirty(dst)
    }

    fn touch_file(&self, path: &str, timestamp_ms: u64) -> Result<(), BoxError> {
        self.inner.touch_file(path, timestamp_ms)?;
        self.record_dirty(path)
    }

    fn http_get(&self, url: &str) -> Result<Vec<u8>, BoxError> {
        self.inner.http_get(url)
    }

    fn snapshot_files(&self) -> Result<BTreeMap<String, Vec<u8>>, BoxError> {
        self.inner.snapshot_files()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_ios_backing_host_dir(
    container_id: &str,
    bookmark_token: &str,
    container_root: &str,
) -> Option<PathBuf> {
    for candidate in [container_root, bookmark_token, container_id] {
        let trimmed = candidate.trim();
        if trimmed.is_empty()
            || trimmed == ROOT_SLASH
            || trimmed == "\\"
            || trimmed == DEFAULT_ROOT_PATH
        {
            continue;
        }
        let path = normalize_host_root_path(trimmed);
        if path.is_dir() {
            return Some(path);
        }
        if let Some(parent) = path.parent()
            && parent != Path::new(ROOT_SLASH)
            && parent != Path::new("")
            && parent.is_dir()
        {
            match std::fs::create_dir_all(&path) {
                Ok(()) => return Some(path),
                Err(err) => {
                    tracing::debug!(error = %err, path = %path.display(), "failed creating iOS backing host dir");
                }
            }
        }
    }
    None
}

/// iOS Security-Scoped Document Container VFS (`aarch64-apple-ios`).
#[derive(Debug)]
pub struct IosSecurityScopedVfs {
    container_id: String,
    bookmark_token: String,
    access_active: RwLock<bool>,
    #[cfg(not(target_arch = "wasm32"))]
    host_vfs: Option<OsBoxVfs>,
    inner: InMemoryBoxVfs,
}

impl IosSecurityScopedVfs {
    /// Creates a new `IosSecurityScopedVfs` for `container_id` and `bookmark_token`.
    #[must_use]
    pub fn new(container_id: &str, bookmark_token: &str, container_root: &str) -> Self {
        let inner = InMemoryBoxVfs::new(container_root);
        #[cfg(not(target_arch = "wasm32"))]
        let host_vfs = resolve_ios_backing_host_dir(container_id, bookmark_token, container_root)
            .map(|host_dir| {
                OsBoxVfs::with_virtual_root(&host_dir.to_string_lossy(), inner.root_path())
            });
        Self {
            container_id: container_id.to_owned(),
            bookmark_token: bookmark_token.to_owned(),
            access_active: RwLock::new(true),
            #[cfg(not(target_arch = "wasm32"))]
            host_vfs,
            inner,
        }
    }

    /// Returns `true` when this container VFS is backed by a real host OS directory on disk.
    #[must_use]
    pub const fn is_host_backed(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host_vfs.is_some()
        }
        #[cfg(target_arch = "wasm32")]
        {
            false
        }
    }

    /// Returns the backing host directory path if this container is bound to an on-disk folder.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn host_root_path(&self) -> Option<&Path> {
        self.host_vfs.as_ref().map(|h| h.host_root.as_path())
    }

    /// Returns the iOS document container identifier.
    #[must_use]
    pub fn container_id(&self) -> &str {
        &self.container_id
    }

    /// Returns the security-scoped bookmark token string.
    #[must_use]
    pub fn bookmark_token(&self) -> &str {
        &self.bookmark_token
    }

    /// Transitions the security-scoped resource lease state (`active = true` or `false`).
    ///
    /// # Errors
    ///
    /// Returns [`BoxError::IoError`] if the lease state lock is poisoned.
    pub fn set_security_scope_active(&self, active: bool) -> Result<(), BoxError> {
        {
            let mut guard = self
                .access_active
                .write()
                .map_err(|err| BoxError::IoError {
                    path: self.inner.root_path().to_owned(),
                    detail: format!("security scope lock poisoned: {err}"),
                })?;
            *guard = active;
        }
        Ok(())
    }

    fn ensure_scope_active(&self, path: &str) -> Result<(), BoxError> {
        let is_active = *self.access_active.read().map_err(|err| BoxError::IoError {
            path: path.to_owned(),
            detail: format!("security scope lock poisoned: {err}"),
        })?;
        if !is_active {
            return Err(BoxError::PermissionDenied {
                path: path.to_owned(),
                reason: format!(
                    "iOS security-scoped resource lease is inactive for container '{}'",
                    self.container_id
                ),
            });
        }
        Ok(())
    }

    fn translate_scoped_path(&self, path: &str) -> String {
        let root = self.inner.root_path();
        if root != DEFAULT_ROOT_PATH {
            if path == DEFAULT_ROOT_PATH {
                return root.to_owned();
            }
            if let Some(rel) = path.strip_prefix("/workspace/") {
                return format!("{}/{rel}", root.trim_end_matches('/'));
            }
        }
        path.to_owned()
    }
}

impl BoxVfs for IosSecurityScopedVfs {
    fn root_path(&self) -> &str {
        self.inner.root_path()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn is_symlink(&self, path: &str) -> bool {
        if let Err(err) = self.ensure_scope_active(path) {
            tracing::trace!(error = %err, path, "iOS scope inactive in is_symlink");
            return false;
        }
        let scoped = self.translate_scoped_path(path);
        if let Some(ref host) = self.host_vfs {
            return host.is_symlink(&scoped);
        }
        self.inner.is_symlink(&scoped)
    }

    fn read_file(&self, path: &str) -> Result<Vec<u8>, BoxError> {
        self.ensure_scope_active(path)?;
        let scoped = self.translate_scoped_path(path);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            return match host.read_file(&scoped) {
                Ok(bytes) => {
                    if let Err(err) = self.inner.write_file(&scoped, &bytes) {
                        tracing::debug!(?err, "failed syncing IosSecurityScopedVfs read cache");
                    }
                    Ok(bytes)
                }
                Err(host_err) => self.inner.read_file(&scoped).or(Err(host_err)),
            };
        }
        self.inner.read_file(&scoped)
    }

    fn write_file(&self, path: &str, contents: &[u8]) -> Result<(), BoxError> {
        self.ensure_scope_active(path)?;
        let scoped = self.translate_scoped_path(path);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            host.write_file(&scoped, contents)?;
        }
        self.inner.write_file(&scoped, contents)
    }

    fn remove_file(&self, path: &str) -> Result<(), BoxError> {
        self.ensure_scope_active(path)?;
        let scoped = self.translate_scoped_path(path);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            let host_res = host.remove_file(&scoped);
            let mem_res = self.inner.remove_file(&scoped);
            return host_res.or(mem_res);
        }
        self.inner.remove_file(&scoped)
    }

    fn remove_dir_all(&self, path: &str) -> Result<(), BoxError> {
        self.ensure_scope_active(path)?;
        let scoped = self.translate_scoped_path(path);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            let host_res = host.remove_dir_all(&scoped);
            let mem_res = self.inner.remove_dir_all(&scoped);
            return host_res.or(mem_res);
        }
        self.inner.remove_dir_all(&scoped)
    }

    fn create_dir_all(&self, path: &str) -> Result<(), BoxError> {
        self.ensure_scope_active(path)?;
        let scoped = self.translate_scoped_path(path);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            host.create_dir_all(&scoped)?;
        }
        self.inner.create_dir_all(&scoped)
    }

    fn list_dir(&self, path: &str) -> Result<Vec<VfsDirEntry>, BoxError> {
        self.ensure_scope_active(path)?;
        let scoped = self.translate_scoped_path(path);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            return host.list_dir(&scoped);
        }
        self.inner.list_dir(&scoped)
    }

    fn metadata(&self, path: &str) -> Result<VfsMetadata, BoxError> {
        self.ensure_scope_active(path)?;
        let scoped = self.translate_scoped_path(path);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            return host
                .metadata(&scoped)
                .or_else(|_host_err| self.inner.metadata(&scoped));
        }
        self.inner.metadata(&scoped)
    }

    fn exists(&self, path: &str) -> bool {
        if let Err(err) = self.ensure_scope_active(path) {
            tracing::trace!(error = %err, path, "iOS scope inactive in exists");
            return false;
        }
        let scoped = self.translate_scoped_path(path);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            return host.exists(&scoped) || self.inner.exists(&scoped);
        }
        self.inner.exists(&scoped)
    }

    fn rename_path(&self, src: &str, dst: &str) -> Result<(), BoxError> {
        self.ensure_scope_active(src)?;
        self.ensure_scope_active(dst)?;
        let scoped_src = self.translate_scoped_path(src);
        let scoped_dst = self.translate_scoped_path(dst);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            host.rename_path(&scoped_src, &scoped_dst)?;
            if self.inner.exists(&scoped_src)
                && let Err(err) = self.inner.rename_path(&scoped_src, &scoped_dst)
            {
                tracing::debug!(?err, "failed syncing IosSecurityScopedVfs rename cache");
            }
            return Ok(());
        }
        self.inner.rename_path(&scoped_src, &scoped_dst)
    }

    fn touch_file(&self, path: &str, timestamp_ms: u64) -> Result<(), BoxError> {
        self.ensure_scope_active(path)?;
        let scoped = self.translate_scoped_path(path);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            host.touch_file(&scoped, timestamp_ms)?;
        }
        self.inner.touch_file(&scoped, timestamp_ms)
    }

    fn http_get(&self, url: &str) -> Result<Vec<u8>, BoxError> {
        self.ensure_scope_active(url)?;
        self.inner.http_get(url)
    }

    fn snapshot_files(&self) -> Result<BTreeMap<String, Vec<u8>>, BoxError> {
        self.ensure_scope_active(self.inner.root_path())?;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            return host.snapshot_files();
        }
        self.inner.snapshot_files()
    }

    fn snapshot_entries(&self) -> Result<BTreeMap<String, VfsSnapshotEntry>, BoxError> {
        self.ensure_scope_active(self.inner.root_path())?;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref host) = self.host_vfs {
            return host.snapshot_entries();
        }
        self.inner.snapshot_entries()
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn test_os_box_vfs_blocks_symlink_and_dangling_symlink_escapes() {
        let base = std::env::temp_dir().join(format!("flm_box_sym_test_{}", std::process::id()));
        let ws_root = base.join("ws");
        let outside_dir = base.join("outside");
        std::fs::create_dir_all(&ws_root).expect("create ws_root");
        std::fs::create_dir_all(&outside_dir).expect("create outside_dir");
        let outside_file = outside_dir.join("secret.txt");
        std::fs::write(&outside_file, b"outside_secret").expect("write outside_file");

        std::os::unix::fs::symlink(&outside_dir, ws_root.join("sym_dir")).expect("symlink dir");
        std::os::unix::fs::symlink(&outside_file, ws_root.join("sym_file")).expect("symlink file");
        let dangling_target = outside_dir.join("created_via_dangling.txt");
        std::os::unix::fs::symlink(&dangling_target, ws_root.join("dangling_link"))
            .expect("dangling symlink");

        let vfs = OsBoxVfs::new(&ws_root.to_string_lossy());
        assert!(vfs.is_symlink("/workspace/sym_file"));
        assert!(vfs.is_symlink("/workspace/dangling_link"));

        assert!(matches!(
            vfs.list_dir("/workspace/sym_dir"),
            Err(BoxError::PermissionDenied { .. })
        ));
        assert!(matches!(
            vfs.remove_file("/workspace/sym_file"),
            Err(BoxError::PermissionDenied { .. })
        ));
        assert!(matches!(
            vfs.rename_path("/workspace/sym_file", "/workspace/stolen.txt"),
            Err(BoxError::PermissionDenied { .. })
        ));
        assert!(matches!(
            vfs.write_file("/workspace/dangling_link", b"pwned"),
            Err(BoxError::PermissionDenied { .. })
        ));
        assert!(!dangling_target.exists());
        let _cleanup = std::fs::remove_dir_all(&base);
    }
}
