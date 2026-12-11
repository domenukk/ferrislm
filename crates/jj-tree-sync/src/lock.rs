//! Two-tier re-entrant workspace VCS lock (`with_workspace_vcs_lock`), non-blocking
//! lock status probing (`is_workspace_vcs_locked`), and orphan `.git`/`.jj` lockfile reaping.

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

/// Advisory kernel `flock` filename stored inside `.jj/` (or `.git/`).
pub const VCS_FLOCK_FILENAME: &str = "vcs_session.flock";

/// Known transient lockfiles left behind by `SIGKILL`ed Git or Jujutsu processes.
pub const ORPHAN_VCS_LOCK_REL_PATHS: &[&str] = &[
    ".git/index.lock",
    ".git/HEAD.lock",
    ".git/packed-refs.lock",
    ".git/config.lock",
    ".git/shallow.lock",
    ".jj/working_copy/working_copy.lock",
    ".jj/repo/op_heads/heads.lock",
];

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static HELD_WORKSPACE_LOCKS: RefCell<BTreeSet<PathBuf>> = const { RefCell::new(BTreeSet::new()) };
}

fn workspace_mutex_table() -> &'static Mutex<BTreeMap<PathBuf, Arc<Mutex<()>>>> {
    static TABLE: OnceLock<Mutex<BTreeMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn canonical_lock_key(workspace_root: &Path) -> PathBuf {
    fs::canonicalize(workspace_root).unwrap_or_else(|err| {
        tracing::trace!(error = %err, "canonicalize workspace_root fallback");
        workspace_root.to_path_buf()
    })
}

fn get_workspace_mutex(key: &Path) -> Arc<Mutex<()>> {
    let mut table = workspace_mutex_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Arc::clone(
        table
            .entry(key.to_path_buf())
            .or_insert_with(|| Arc::new(Mutex::new(()))),
    )
}

struct ThreadReentrancyGuard {
    key: PathBuf,
}

impl Drop for ThreadReentrancyGuard {
    fn drop(&mut self) {
        HELD_WORKSPACE_LOCKS.with(|set| {
            if !set.borrow_mut().remove(&self.key) {
                tracing::trace!(path = %self.key.display(), "ThreadReentrancyGuard key was already absent");
            }
        });
    }
}

/// Returns `true` if `workspace_root` is currently locked by another thread or external process.
///
/// If the current thread already holds the lock re-entrantly, returns `false` so same-thread
/// status queries can proceed.
#[must_use]
pub fn is_workspace_vcs_locked(workspace_root: &Path) -> bool {
    let key = canonical_lock_key(workspace_root);
    let held_by_self = HELD_WORKSPACE_LOCKS.with(|set| set.borrow().contains(&key));
    if held_by_self {
        return false;
    }
    let mtx = get_workspace_mutex(&key);
    let Ok(in_proc_guard) = mtx.try_lock() else {
        return true;
    };
    #[cfg(not(target_arch = "wasm32"))]
    let locked = is_flock_held_by_other_process(workspace_root);
    #[cfg(target_arch = "wasm32")]
    let locked = false;
    drop(in_proc_guard);
    locked
}

fn is_non_symlink_dir(path: &Path) -> bool {
    match fs::symlink_metadata(path) {
        Ok(meta) => !meta.file_type().is_symlink() && meta.is_dir(),
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "directory symlink_metadata check skipped");
            false
        }
    }
}

fn has_symlink_parent_component(workspace_root: &Path, rel_path: &str) -> bool {
    let rel = Path::new(rel_path);
    let Some(parent) = rel.parent() else {
        return false;
    };
    let mut cur = workspace_root.to_path_buf();
    for comp in parent.components() {
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => return true,
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(error = %err, path = %cur.display(), "lock parent component absent");
                return false;
            }
        }
    }
    false
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_flock_path(workspace_root: &Path) -> PathBuf {
    workspace_root.join(format!(".{VCS_FLOCK_FILENAME}"))
}

#[cfg(not(target_arch = "wasm32"))]
fn is_flock_held_by_other_process(workspace_root: &Path) -> bool {
    if !is_non_symlink_dir(workspace_root) {
        return false;
    }
    let flock_path = resolve_flock_path(workspace_root);
    if let Err(err) = crate::heal::verify_no_symlink_components(workspace_root, &flock_path) {
        tracing::trace!(error = %err, path = %flock_path.display(), "flock path failed symlink check");
        return false;
    }
    match fs::symlink_metadata(&flock_path) {
        Ok(meta) if !meta.file_type().is_symlink() && meta.is_file() => {}
        Ok(_) => return false,
        Err(err) => {
            tracing::trace!(error = %err, path = %flock_path.display(), "flock file absent during probe");
            return false;
        }
    }
    let Ok(file) = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&flock_path)
    else {
        return false;
    };
    match file.try_lock() {
        Ok(()) => {
            if let Err(err) = file.unlock() {
                tracing::trace!(error = %err, "Failed unlocking probed flock file");
            }
            false
        }
        Err(err) => {
            tracing::trace!(error = %err, "VCS flock is currently held by another process");
            true
        }
    }
}

/// Executes `f` while holding the two-tier re-entrant VCS lock for `workspace_root`.
///
/// Acquires both the in-process `Mutex` and cross-process kernel `flock`, automatically reaping
/// any orphan `.git/*.lock` and `.jj/**/*.lock` files upon lock acquisition.
pub fn with_workspace_vcs_lock<T, F>(workspace_root: &Path, f: F) -> T
where
    F: FnOnce() -> T,
{
    let key = canonical_lock_key(workspace_root);
    let already_held = HELD_WORKSPACE_LOCKS.with(|set| set.borrow().contains(&key));
    if already_held {
        return f();
    }

    let mtx = get_workspace_mutex(&key);
    let proc_guard = mtx
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    #[cfg(not(target_arch = "wasm32"))]
    let flock_file = acquire_exclusive_flock_file(workspace_root);
    let reap_count = reap_orphan_vcs_locks(workspace_root);
    if reap_count > 0 {
        tracing::debug!(reap_count, "Reaped orphan VCS locks on lock acquisition");
    }

    HELD_WORKSPACE_LOCKS.with(|set| {
        if !set.borrow_mut().insert(key.clone()) {
            tracing::trace!(path = %key.display(), "Workspace lock key was already in thread-local set");
        }
    });
    let thread_guard = ThreadReentrancyGuard { key };
    let out = f();
    drop(thread_guard);
    #[cfg(not(target_arch = "wasm32"))]
    drop(flock_file);
    drop(proc_guard);
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn acquire_exclusive_flock_file(workspace_root: &Path) -> Option<fs::File> {
    if !is_non_symlink_dir(workspace_root) {
        return None;
    }
    let flock_path = resolve_flock_path(workspace_root);
    if let Err(err) = crate::heal::verify_no_symlink_components(workspace_root, &flock_path) {
        tracing::warn!(error = %err, path = %flock_path.display(), "Refusing VCS flock with symlink component");
        return None;
    }
    match fs::symlink_metadata(&flock_path) {
        Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => {
            tracing::warn!(
                path = %flock_path.display(),
                "Refusing to open symlink or non-regular VCS flock path"
            );
            return None;
        }
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            tracing::trace!(error = %err, path = %flock_path.display(), "VCS flock metadata check failed");
            return None;
        }
    }
    let file = match fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&flock_path)
    {
        Ok(f) => f,
        Err(err) => {
            tracing::trace!(error = %err, path = %flock_path.display(), "Could not open VCS flock file");
            return None;
        }
    };
    if let Err(err) = file.lock() {
        tracing::warn!(error = %err, path = %flock_path.display(), "Kernel file.lock() failed for VCS flock");
        return None;
    }
    Some(file)
}

/// Removes orphan `.git/*.lock` and `.jj/**/*.lock` files inside `workspace_root`.
///
/// Must only be called when the workspace VCS lock is held (or during recovery startup).
pub fn reap_orphan_vcs_locks(workspace_root: &Path) -> usize {
    if !is_non_symlink_dir(workspace_root) {
        return 0;
    }
    let mut reaped = 0usize;
    for rel in ORPHAN_VCS_LOCK_REL_PATHS {
        if has_symlink_parent_component(workspace_root, rel) {
            continue;
        }
        let lock_path = workspace_root.join(rel);
        if let Err(err) = crate::heal::verify_no_symlink_components(workspace_root, &lock_path) {
            tracing::trace!(error = %err, path = %lock_path.display(), "Skipping symlinked lock path");
            continue;
        }
        match fs::symlink_metadata(&lock_path) {
            Ok(meta) if !meta.file_type().is_symlink() && meta.is_file() => {
                match fs::remove_file(&lock_path) {
                    Ok(()) => {
                        tracing::info!(path = %lock_path.display(), "Reaped orphan VCS lockfile");
                        reaped += 1;
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, path = %lock_path.display(), "Failed removing orphan VCS lockfile");
                    }
                }
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(error = %err, path = %lock_path.display(), "Orphan lockfile not present");
            }
        }
    }
    if is_non_symlink_dir(&workspace_root.join(".git")) {
        reaped += reap_refs_lockfiles_recursive(workspace_root, &workspace_root.join(".git/refs"));
    }
    reaped
}

fn reap_refs_lockfiles_recursive(workspace_root: &Path, dir: &Path) -> usize {
    if let Err(err) = crate::heal::verify_no_symlink_components(workspace_root, dir) {
        tracing::trace!(error = %err, path = %dir.display(), "Skipping symlinked refs dir");
        return 0;
    }
    let Ok(dir_meta) = fs::symlink_metadata(dir) else {
        return 0;
    };
    if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
        return 0;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut reaped = 0usize;
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        if let Err(err) = crate::heal::verify_no_symlink_components(workspace_root, &path) {
            tracing::trace!(error = %err, path = %path.display(), "Skipping symlinked refs entry");
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            reaped += reap_refs_lockfiles_recursive(workspace_root, &path);
        } else if path.extension().and_then(|e| e.to_str()) == Some("lock") {
            match fs::remove_file(&path) {
                Ok(()) => reaped += 1,
                Err(err) => {
                    tracing::trace!(error = %err, path = %path.display(), "Failed removing refs lockfile");
                }
            }
        }
    }
    reaped
}
