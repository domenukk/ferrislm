#![forbid(unsafe_code)]
//! First-class `WorkspaceContext` (`workspace_root` + relative `cwd` + `BoxVfs`) across all tools (`L73.A.1`).
//!
//! Resolves all relative paths across file, shell, and python tools against `root.join(&cwd)`
//! under strict canonical sandbox containment (never `std::env::current_dir`).

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    path::{Component, Path, PathBuf},
    sync::{Arc, RwLock},
};

pub use flm_config::security::SandboxPathError as SandboxEscape;
use flm_config::security::{canonicalize_clean, resolve_sandboxed_path, strip_windows_verbatim};
use serde::{Deserialize, Serialize};

/// Workspace root descriptor shared across sessions and tools (`L73.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceRoot {
    /// Stable identifier for the workspace root (e.g. `"default"` or UUID).
    pub id: String,
    /// Canonical absolute path to the workspace root directory.
    pub path: PathBuf,
    /// Human-readable display name.
    pub display_name: String,
}

impl WorkspaceRoot {
    /// Creates a new [`WorkspaceRoot`] from a canonicalized host directory path.
    #[must_use]
    pub fn from_canonical_path(id: impl Into<String>, path: PathBuf) -> Self {
        let clean = strip_windows_verbatim(path.clone());
        let display_name = clean.file_name().map_or_else(
            || "workspace".to_owned(),
            |n| n.to_string_lossy().into_owned(),
        );
        Self {
            id: id.into(),
            path,
            display_name,
        }
    }

    /// Joins a validated [`RelativePathBuf`] onto this workspace root.
    #[must_use]
    pub fn join(&self, rel: &RelativePathBuf) -> PathBuf {
        if rel.0.is_empty() {
            self.path.clone()
        } else {
            self.path.join(&rel.0)
        }
    }
}

/// Validated relative path within a [`WorkspaceRoot`] (no leading `/` or escaping `..`) (`L73.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
pub struct RelativePathBuf(String);

impl RelativePathBuf {
    /// Root-level empty relative path (`""`).
    #[must_use]
    pub const fn root() -> Self {
        Self(String::new())
    }

    /// Parses and normalizes a relative path, rejecting any upward traversal (`..`) past root.
    ///
    /// # Errors
    /// Returns [`SandboxEscape::EscapeDetected`] if `raw` escapes the root.
    pub fn parse_contained(raw: &str, sandbox_root: &Path) -> Result<Self, SandboxEscape> {
        let trimmed = raw.trim().trim_start_matches('/');
        let mut parts: Vec<String> = Vec::new();
        for comp in Path::new(trimmed).components() {
            match comp {
                Component::CurDir | Component::RootDir => {}
                Component::Normal(seg) => {
                    parts.push(seg.to_string_lossy().into_owned());
                }
                Component::ParentDir => {
                    if parts.pop().is_none() {
                        return Err(SandboxEscape::EscapeDetected {
                            reason: format!(
                                "SandboxEscape: path '{raw}' escapes workspace root '{}'",
                                sandbox_root.display()
                            ),
                        });
                    }
                }
                Component::Prefix(_) => {
                    return Err(SandboxEscape::EscapeDetected {
                        reason: format!(
                            "SandboxEscape: path prefix '{raw}' outside workspace root '{}'",
                            sandbox_root.display()
                        ),
                    });
                }
            }
        }
        Ok(Self(parts.join("/")))
    }

    /// Returns the relative path string (`""` for workspace root, or `"subdir/nested"`).
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns the relative path as a [`Path`].
    #[must_use]
    pub fn as_path(&self) -> &Path {
        Path::new(&self.0)
    }

    /// Returns the virtual `pwd` string (`"/"` for workspace root, or `"/subdir/nested"`).
    #[must_use]
    pub fn to_pwd_string(&self) -> String {
        if self.0.is_empty() {
            "/".to_owned()
        } else {
            format!("/{}", self.0)
        }
    }
}

impl fmt::Display for RelativePathBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Cross-platform virtual filesystem trait (`BoxVfs`) backing [`WorkspaceContext`] (`L73.A.1`, `L73.A.2`).
pub trait BoxVfs: Send + Sync + fmt::Debug {
    /// Returns `true` if `abs_path` exists and is a directory.
    fn is_dir(&self, abs_path: &Path) -> bool;

    /// Creates `abs_path` and all parent directories.
    ///
    /// # Errors
    /// Returns an I/O error description if directory creation fails.
    fn create_dir_all(&self, abs_path: &Path) -> Result<(), String>;

    /// Reads UTF-8 text from `abs_path`.
    ///
    /// # Errors
    /// Returns an I/O error description if reading fails.
    fn read_to_string(&self, abs_path: &Path) -> Result<String, String>;

    /// Writes `bytes` to `abs_path`.
    ///
    /// # Errors
    /// Returns an I/O error description if writing fails.
    fn write_bytes(&self, abs_path: &Path, bytes: &[u8]) -> Result<(), String>;

    /// Identifies the VFS implementation kind (`"host"`, `"memory"`).
    fn vfs_kind(&self) -> &'static str {
        "host"
    }

    /// Confines the lexically normalized `rel` beneath canonical `root`, returning the absolute
    /// path this backend will actually touch (`L164.A.4`).
    ///
    /// The default (host) implementation canonicalizes through
    /// [`resolve_sandboxed_path`], following every existing symlink in `rel` so a link that
    /// points outside `root` is rejected instead of being written through.
    ///
    /// # Errors
    /// Returns [`SandboxEscape::EscapeDetected`] if the resolved target leaves `root`, or
    /// [`SandboxEscape::ResolutionFailed`] / [`SandboxEscape::BaseNotFound`] if it cannot be resolved.
    fn confine(&self, root: &Path, rel: &RelativePathBuf) -> Result<PathBuf, SandboxEscape> {
        let query = if rel.as_str().is_empty() {
            CURRENT_DIR_QUERY
        } else {
            rel.as_str()
        };
        resolve_sandboxed_path(root, query)
    }
}

/// Relative query naming the confinement root itself.
const CURRENT_DIR_QUERY: &str = ".";

/// Default host OS filesystem implementation of [`BoxVfs`].
#[derive(Debug, Clone, Default)]
pub struct HostFsVfs;

impl BoxVfs for HostFsVfs {
    fn is_dir(&self, abs_path: &Path) -> bool {
        abs_path.is_dir()
    }

    fn create_dir_all(&self, abs_path: &Path) -> Result<(), String> {
        std::fs::create_dir_all(abs_path).map_err(|e| e.to_string())
    }

    fn read_to_string(&self, abs_path: &Path) -> Result<String, String> {
        std::fs::read_to_string(abs_path).map_err(|e| e.to_string())
    }

    /// Writes `bytes` without following a symlink in the final path component, so a link
    /// planted after [`WorkspaceContext::resolve`] cannot redirect the write (`L164.A.4`).
    fn write_bytes(&self, abs_path: &Path, bytes: &[u8]) -> Result<(), String> {
        use std::io::Write as _;
        if let Some(parent) = abs_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.custom_flags(libc::O_NOFOLLOW);
        }
        #[cfg(not(unix))]
        match std::fs::symlink_metadata(abs_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "refusing to write through symlink '{}'",
                    abs_path.display()
                ));
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(format!(
                    "failed to inspect '{}' before writing: {err}",
                    abs_path.display()
                ));
            }
        }
        let mut file = options
            .open(abs_path)
            .map_err(|e| format!("failed to open '{}' for writing: {e}", abs_path.display()))?;
        file.write_all(bytes).map_err(|e| e.to_string())
    }

    fn vfs_kind(&self) -> &'static str {
        "host"
    }
}

/// Pure in-memory [`BoxVfs`] implementation for `WebWasm` and isolated unit tests (`L73.A.1`, `L73.A.2`).
#[derive(Debug, Clone, Default)]
pub struct InMemoryBoxVfs {
    files: Arc<RwLock<BTreeMap<PathBuf, Vec<u8>>>>,
    dirs: Arc<RwLock<BTreeSet<PathBuf>>>,
}

/// Directory entry metadata returned by virtual filesystem operations (`L73.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VfsDirEntry {
    /// Entry file or directory name.
    pub name: String,
    /// Whether the entry is a directory.
    pub is_dir: bool,
    /// File size in bytes (or 0 for directories).
    pub size_bytes: u64,
}

impl InMemoryBoxVfs {
    /// Creates a new in-memory VFS initialized with `root_dir`.
    #[must_use]
    pub fn new(root_dir: PathBuf) -> Self {
        let mut set = BTreeSet::new();
        set.insert(root_dir);
        Self {
            files: Arc::new(RwLock::new(BTreeMap::new())),
            dirs: Arc::new(RwLock::new(set)),
        }
    }

    /// Writes raw file bytes to `abs_path`.
    ///
    /// # Errors
    /// Returns an error description if directory creation fails.
    pub fn write_file(&self, abs_path: &Path, bytes: &[u8]) -> Result<(), String> {
        self.write_bytes(abs_path, bytes)
    }

    /// Reads directory entries from `dir_path`.
    ///
    /// # Errors
    /// Returns an error description if directory access fails.
    pub fn read_dir(&self, dir_path: &Path) -> Result<Vec<VfsDirEntry>, String> {
        let files = match self.files.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let dirs = match self.dirs.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        let mut entries = Vec::new();
        for (fpath, content) in files.iter() {
            if let Some(parent) = fpath.parent()
                && parent == dir_path
                && let Some(fname) = fpath.file_name()
            {
                entries.push(VfsDirEntry {
                    name: fname.to_string_lossy().into_owned(),
                    is_dir: false,
                    size_bytes: content.len() as u64,
                });
            }
        }
        drop(files);
        for dpath in dirs.iter() {
            if let Some(parent) = dpath.parent()
                && parent == dir_path
                && let Some(dname) = dpath.file_name()
            {
                entries.push(VfsDirEntry {
                    name: dname.to_string_lossy().into_owned(),
                    is_dir: true,
                    size_bytes: 0,
                });
            }
        }
        drop(dirs);
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(entries)
    }
}

impl BoxVfs for InMemoryBoxVfs {
    fn is_dir(&self, abs_path: &Path) -> bool {
        let guard = match self.dirs.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.contains(abs_path)
    }

    fn create_dir_all(&self, abs_path: &Path) -> Result<(), String> {
        let mut guard = match self.dirs.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let mut cur = PathBuf::new();
        for comp in abs_path.components() {
            cur.push(comp);
            guard.insert(cur.clone());
        }
        drop(guard);
        Ok(())
    }

    fn read_to_string(&self, abs_path: &Path) -> Result<String, String> {
        let guard = match self.files.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let bytes = guard
            .get(abs_path)
            .cloned()
            .ok_or_else(|| format!("file not found in BoxVfs: {}", abs_path.display()));
        drop(guard);
        String::from_utf8(bytes?).map_err(|e| e.to_string())
    }

    fn write_bytes(&self, abs_path: &Path, bytes: &[u8]) -> Result<(), String> {
        if let Some(parent) = abs_path.parent() {
            self.create_dir_all(parent)?;
        }
        let mut guard = match self.files.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.insert(abs_path.to_path_buf(), bytes.to_vec());
        drop(guard);
        Ok(())
    }

    fn vfs_kind(&self) -> &'static str {
        "memory"
    }

    /// The in-memory backend has no symlinks, so lexical confinement is exact.
    fn confine(&self, root: &Path, rel: &RelativePathBuf) -> Result<PathBuf, SandboxEscape> {
        Ok(if rel.as_str().is_empty() {
            root.to_path_buf()
        } else {
            root.join(rel.as_path())
        })
    }
}

#[derive(Serialize, Deserialize)]
struct WorkspaceContextSerde {
    root: WorkspaceRoot,
    cwd: RelativePathBuf,
    vfs_kind: String,
}

/// First-class per-session workspace context (`{ root, cwd, vfs }`) (`L73.A.1`).
#[derive(Debug, Clone)]
pub struct WorkspaceContext {
    /// Canonical workspace root.
    pub root: WorkspaceRoot,
    /// Current working directory relative to `root`.
    pub cwd: RelativePathBuf,
    /// Active virtual or host filesystem backend.
    pub vfs: Arc<dyn BoxVfs>,
}

impl Serialize for WorkspaceContext {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        WorkspaceContextSerde {
            root: self.root.clone(),
            cwd: self.cwd.clone(),
            vfs_kind: self.vfs.vfs_kind().to_owned(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for WorkspaceContext {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let helper = WorkspaceContextSerde::deserialize(deserializer)?;
        let vfs: Arc<dyn BoxVfs> = if helper.vfs_kind == "memory" {
            Arc::new(InMemoryBoxVfs::new(helper.root.path.clone()))
        } else {
            Arc::new(HostFsVfs)
        };
        Ok(Self {
            root: helper.root,
            cwd: helper.cwd,
            vfs,
        })
    }
}

impl PartialEq for WorkspaceContext {
    fn eq(&self, other: &Self) -> bool {
        self.root == other.root
            && self.cwd == other.cwd
            && self.vfs.vfs_kind() == other.vfs.vfs_kind()
    }
}

impl Eq for WorkspaceContext {}

impl Default for WorkspaceContext {
    fn default() -> Self {
        Self {
            root: WorkspaceRoot {
                id: "default".to_owned(),
                path: PathBuf::from("/workspace"),
                display_name: "workspace".to_owned(),
            },
            cwd: RelativePathBuf::root(),
            vfs: Arc::new(HostFsVfs),
        }
    }
}

impl WorkspaceContext {
    /// Creates a [`WorkspaceContext`] rooted at `root_path` with `cwd = ""` and [`HostFsVfs`].
    ///
    /// # Errors
    /// Returns [`SandboxEscape::BaseNotFound`] if `root_path` cannot be canonicalized.
    pub fn new(root_path: impl AsRef<Path>) -> Result<Self, SandboxEscape> {
        let input_path = root_path.as_ref();
        let canonical = if input_path.to_string_lossy().starts_with(r"\\?\") {
            input_path.canonicalize()
        } else {
            canonicalize_clean(input_path)
        }
        .map_err(|e| SandboxEscape::BaseNotFound {
            detail: format!(
                "failed to canonicalize workspace root '{}': {e}",
                input_path.display()
            ),
        })?;
        Ok(Self {
            root: WorkspaceRoot::from_canonical_path("default", canonical),
            cwd: RelativePathBuf::root(),
            vfs: Arc::new(HostFsVfs),
        })
    }

    /// Creates a default [`WorkspaceContext`] rooted at `root_path`.
    ///
    /// # Errors
    /// Returns [`SandboxEscape::BaseNotFound`] if `root_path` cannot be canonicalized.
    pub fn default_for_root(root_path: impl AsRef<Path>) -> Result<Self, SandboxEscape> {
        Self::new(root_path)
    }

    /// Creates a [`WorkspaceContext`] from explicit components.
    #[must_use]
    pub fn with_vfs(root: WorkspaceRoot, cwd: RelativePathBuf, vfs: Arc<dyn BoxVfs>) -> Self {
        Self { root, cwd, vfs }
    }

    /// Returns the canonical workspace root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root.path
    }

    /// Returns the relative current working directory.
    #[must_use]
    pub const fn cwd(&self) -> &RelativePathBuf {
        &self.cwd
    }

    /// Returns the effective absolute working directory (`root.join(&cwd)`).
    #[must_use]
    pub fn effective_cwd(&self) -> PathBuf {
        self.root.join(&self.cwd)
    }

    /// Resolves `self.root.join(&self.cwd)` as the absolute current working directory.
    #[must_use]
    pub fn current_dir(&self) -> PathBuf {
        self.effective_cwd()
    }

    /// Returns the virtual `pwd` display path (`"/"` or `"/subdir"`).
    #[must_use]
    pub fn pwd_display(&self) -> String {
        self.cwd.to_pwd_string()
    }

    /// Resolves `input` inside this workspace root, returning the canonicalized absolute path
    /// or [`SandboxEscape`] if `input` escapes `self.root.path` (`L80.J.1`).
    ///
    /// # Errors
    /// Returns [`SandboxEscape::EscapeDetected`] if `input` resolves outside the workspace root.
    pub fn resolve(&self, input: impl AsRef<Path>) -> Result<PathBuf, SandboxEscape> {
        let (_rel, abs) = self.resolve_relative(input.as_ref())?;
        Ok(abs)
    }

    /// Resolves a candidate relative or workspace-scoped path against `root.join(&cwd)`
    /// under strict canonical containment (never `std::env::current_dir`).
    ///
    /// The returned [`RelativePathBuf`] is the lexical workspace path; the returned absolute path
    /// is confined by [`BoxVfs::confine`], which on the host follows symlinks (`L164.A.4`).
    ///
    /// # Errors
    /// Returns [`SandboxEscape::EscapeDetected`] if the path (lexically or through a symlink)
    /// escapes `self.root.path`.
    pub fn resolve_relative(
        &self,
        input: &Path,
    ) -> Result<(RelativePathBuf, PathBuf), SandboxEscape> {
        const VIRTUAL_CONTAINER_APP_ROOT: &str = "/app";
        let raw_str = input.to_string_lossy();
        if raw_str.contains('\0') {
            return Err(SandboxEscape::InvalidInput {
                reason: "path contains NUL byte".to_owned(),
            });
        }

        let clean_input = strip_windows_verbatim(input.to_path_buf());
        let clean_root = strip_windows_verbatim(self.root.path.clone());
        let input = clean_input.as_path();
        let mut rel_stack: Vec<String> = if input.is_absolute() || input.has_root() {
            let stripped = match input.strip_prefix(&clean_root) {
                Ok(rest) => rest,
                Err(_err)
                    if !clean_root
                        .starts_with(crate::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT)
                        && input
                            .strip_prefix(crate::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT)
                            .is_ok() =>
                {
                    input
                        .strip_prefix(crate::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT)
                        .unwrap_or(input)
                }
                Err(_err)
                    if !clean_root.starts_with(VIRTUAL_CONTAINER_APP_ROOT)
                        && input.strip_prefix(VIRTUAL_CONTAINER_APP_ROOT).is_ok() =>
                {
                    input
                        .strip_prefix(VIRTUAL_CONTAINER_APP_ROOT)
                        .unwrap_or(input)
                }
                Err(_err)
                    if cfg!(any(
                        all(target_vendor = "apple", not(target_os = "macos")),
                        target_os = "android",
                        target_arch = "wasm32"
                    )) && strip_ios_virtual_root_prefix(&clean_root, input).is_some() =>
                {
                    strip_ios_virtual_root_prefix(&clean_root, input).unwrap_or(input)
                }
                Err(err) => {
                    return Err(SandboxEscape::EscapeDetected {
                        reason: format!(
                            "SandboxEscape: absolute path '{}' is outside workspace root '{}' ({err})",
                            input.display(),
                            self.root.path.display()
                        ),
                    });
                }
            };
            let mut acc = Vec::new();
            for comp in stripped.components() {
                match comp {
                    Component::CurDir | Component::RootDir => {}
                    Component::Normal(s) => acc.push(s.to_string_lossy().into_owned()),
                    Component::ParentDir => {
                        if acc.pop().is_none() {
                            return Err(SandboxEscape::EscapeDetected {
                                reason: format!(
                                    "SandboxEscape: path '{}' escapes workspace root '{}'",
                                    input.display(),
                                    self.root.path.display()
                                ),
                            });
                        }
                    }
                    Component::Prefix(_) => {
                        return Err(SandboxEscape::EscapeDetected {
                            reason: format!(
                                "SandboxEscape: path '{}' outside workspace root '{}'",
                                input.display(),
                                self.root.path.display()
                            ),
                        });
                    }
                }
            }
            acc
        } else {
            let mut acc: Vec<String> = if self.cwd.as_str().is_empty() {
                Vec::new()
            } else {
                self.cwd.as_str().split('/').map(str::to_owned).collect()
            };
            for comp in input.components() {
                match comp {
                    Component::CurDir | Component::RootDir => {}
                    Component::Normal(seg) => {
                        acc.push(seg.to_string_lossy().into_owned());
                    }
                    Component::ParentDir => {
                        if acc.pop().is_none() {
                            return Err(SandboxEscape::EscapeDetected {
                                reason: format!(
                                    "SandboxEscape: relative traversal '{}' from '{}' escapes workspace root '{}'",
                                    input.display(),
                                    self.pwd_display(),
                                    self.root.path.display()
                                ),
                            });
                        }
                    }
                    Component::Prefix(_) => {
                        return Err(SandboxEscape::EscapeDetected {
                            reason: format!(
                                "SandboxEscape: path '{}' outside workspace root '{}'",
                                input.display(),
                                self.root.path.display()
                            ),
                        });
                    }
                }
            }
            acc
        };

        rel_stack.retain(|s| !s.is_empty());
        let rel = RelativePathBuf(rel_stack.join("/"));
        let resolved_abs = self.vfs.confine(&self.root.path, &rel)?;
        Ok((rel, resolved_abs))
    }

    /// Resolves `raw_path` relative to `self.effective_cwd`, ensuring it stays strictly within `self.root.path`.
    ///
    /// # Errors
    /// Returns [`SandboxEscape`] on directory traversal escape, symlink escape, or empty/NUL input.
    pub fn resolve_path(&self, raw_path: &str) -> Result<PathBuf, SandboxEscape> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return Err(SandboxEscape::InvalidInput {
                reason: "path cannot be empty".to_owned(),
            });
        }
        let (rel, _) = self.resolve_relative(Path::new(trimmed))?;
        let rel_query = if rel.as_str().is_empty() {
            "."
        } else {
            rel.as_str()
        };
        resolve_sandboxed_path(&self.root.path, rel_query)
    }

    /// Changes the session's relative `cwd` (`cd <target_dir>` / `os.chdir(<target_dir>)`).
    ///
    /// # Errors
    /// Returns [`SandboxEscape::EscapeDetected`] if `target_dir` escapes `root`,
    /// or [`SandboxEscape::BaseNotFound`] if the target directory does not exist.
    pub fn chdir(&mut self, target_dir: impl AsRef<Path>) -> Result<PathBuf, SandboxEscape> {
        let target_ref = target_dir.as_ref();
        let (new_rel, new_abs) = self.resolve_relative(target_ref)?;
        if !self.vfs.is_dir(&new_abs) && !new_abs.is_dir() {
            return Err(SandboxEscape::BaseNotFound {
                detail: format!("directory '{}' does not exist", new_abs.display()),
            });
        }
        self.cwd = new_rel;
        Ok(new_abs)
    }

    /// Alias for [`Self::chdir`] taking `&str`.
    ///
    /// # Errors
    /// Returns [`SandboxEscape`] if `target_dir` escapes root or does not exist.
    pub fn cd(&mut self, target_dir: &str) -> Result<PathBuf, SandboxEscape> {
        self.chdir(Path::new(target_dir))
    }
}

/// Thread-safe handle to a session's [`WorkspaceContext`] shared across File, Shell, and Python tools (`L73.A.1`).
#[derive(Debug, Clone)]
pub struct SharedWorkspaceContext {
    inner: Arc<RwLock<WorkspaceContext>>,
}

impl SharedWorkspaceContext {
    /// Wraps a [`WorkspaceContext`] in a thread-safe shared handle.
    #[must_use]
    pub fn new(ctx: WorkspaceContext) -> Self {
        Self {
            inner: Arc::new(RwLock::new(ctx)),
        }
    }

    /// Returns a snapshot clone of the current [`WorkspaceContext`].
    #[must_use]
    pub fn snapshot(&self) -> WorkspaceContext {
        let guard = match self.inner.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.clone()
    }

    /// Returns the canonical workspace root directory (`PathBuf`).
    #[must_use]
    pub fn root(&self) -> PathBuf {
        self.snapshot().root.path
    }

    /// Returns the current relative `cwd` (`""` for root or `"subdir"`).
    #[must_use]
    pub fn cwd_relative(&self) -> RelativePathBuf {
        self.snapshot().cwd
    }

    /// Returns the current `pwd` display string (`"/"` or `"/subdir"`).
    #[must_use]
    pub fn pwd_display(&self) -> String {
        self.snapshot().pwd_display()
    }

    /// Returns the current effective absolute directory (`root.join(&cwd)`).
    #[must_use]
    pub fn effective_cwd(&self) -> PathBuf {
        self.snapshot().effective_cwd()
    }

    /// Updates the session's `cwd` (`cd <dir>` / `os.chdir(<dir>)`) under strict sandbox containment.
    ///
    /// # Errors
    /// Returns [`SandboxEscape`] if `target_dir` escapes `root`.
    pub fn chdir(&self, target_dir: impl AsRef<Path>) -> Result<PathBuf, SandboxEscape> {
        let mut guard = match self.inner.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.chdir(target_dir)
    }
}

const PREFIX_WORKSPACE: &str = "/workspace";
const PREFIX_PRIVATE_VAR_TMP: &str = "/private/var/tmp";
const PREFIX_VAR_TMP: &str = "/var/tmp";
const PREFIX_DATA_LOCAL_TMP: &str = "/data/local/tmp";
const PREFIX_TMP: &str = "/tmp";
const PREFIX_HOME: &str = "/home";
const PREFIX_USER: &str = "user";
const PREFIX_UBUNTU: &str = "ubuntu";

/// Maps virtual workspace paths (`/workspace/...`, `/tmp/...`) onto the mobile sandbox root.
#[must_use]
pub fn strip_ios_virtual_root_prefix<'a>(clean_root: &Path, input: &'a Path) -> Option<&'a Path> {
    if clean_root != Path::new(PREFIX_WORKSPACE) {
        match input.strip_prefix(PREFIX_WORKSPACE) {
            Ok(rest) => return Some(rest),
            Err(err) => {
                tracing::trace!(error = %err, "input does not start with /workspace");
            }
        }
    }
    if !clean_root.starts_with(PREFIX_TMP)
        && !clean_root.starts_with(PREFIX_PRIVATE_VAR_TMP)
        && !clean_root.starts_with(PREFIX_VAR_TMP)
        && !clean_root.starts_with(PREFIX_DATA_LOCAL_TMP)
    {
        for prefix in [
            PREFIX_PRIVATE_VAR_TMP,
            PREFIX_VAR_TMP,
            PREFIX_DATA_LOCAL_TMP,
            PREFIX_TMP,
        ] {
            match input.strip_prefix(prefix) {
                Ok(rest) => return Some(rest),
                Err(err) => {
                    tracing::trace!(error = %err, prefix, "input does not start with virtual prefix");
                }
            }
        }
    }
    if !clean_root.starts_with(PREFIX_HOME) {
        match input.strip_prefix(PREFIX_HOME) {
            Ok(rest) => {
                for sub in [PREFIX_USER, PREFIX_UBUNTU] {
                    match rest.strip_prefix(sub) {
                        Ok(stripped) if !stripped.as_os_str().is_empty() => return Some(stripped),
                        Ok(_) => {}
                        Err(err) => {
                            tracing::trace!(error = %err, sub, "rest does not start with sub prefix");
                        }
                    }
                }
                if !rest.as_os_str().is_empty() {
                    return Some(rest);
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "input does not start with /home");
            }
        }
    }
    None
}

/// Renders `<project_context>` exposing `pwd` and `cwd` (`L73.A.1`).
#[must_use]
pub fn render_project_context(workspace: &WorkspaceContext) -> String {
    let cwd_display = workspace.cwd.to_string();
    let cwd_str = if cwd_display.is_empty() {
        "."
    } else {
        &cwd_display
    };
    let pwd_str = workspace.effective_cwd().display().to_string();
    crate::prompts::render_project_context_prompt(cwd_str, &pwd_str)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::strip_ios_virtual_root_prefix;

    #[test]
    fn strip_virtual_root_prefix_maps_mobile_and_sandbox_virtual_paths() {
        let ios_root = Path::new("/private/var/mobile/Containers/Data/Application/UUID/Documents");
        assert_eq!(
            strip_ios_virtual_root_prefix(ios_root, Path::new("/workspace/src/main.rs")),
            Some(Path::new("src/main.rs"))
        );
        assert_eq!(
            strip_ios_virtual_root_prefix(ios_root, Path::new("/tmp/l170_probe.txt")),
            Some(Path::new("l170_probe.txt"))
        );
        assert_eq!(
            strip_ios_virtual_root_prefix(ios_root, Path::new("/private/var/tmp/l170_probe.txt")),
            Some(Path::new("l170_probe.txt"))
        );
        assert_eq!(
            strip_ios_virtual_root_prefix(
                ios_root,
                Path::new(concat!("/", "home/user/l170_probe.txt"))
            ),
            Some(Path::new("l170_probe.txt"))
        );
        assert_eq!(
            strip_ios_virtual_root_prefix(ios_root, Path::new(concat!("/", "home/l170_probe.txt"))),
            Some(Path::new("l170_probe.txt"))
        );

        let android_root = Path::new("/data/user/0/com.ferrislm.app/files/workspace");
        assert_eq!(
            strip_ios_virtual_root_prefix(android_root, Path::new("/data/local/tmp/probe.txt")),
            Some(Path::new("probe.txt"))
        );
        assert_eq!(
            strip_ios_virtual_root_prefix(android_root, Path::new("/etc/passwd")),
            None
        );

        let tmp_root = Path::new("/tmp/test_workspace");
        assert_eq!(
            strip_ios_virtual_root_prefix(tmp_root, Path::new("/tmp/other.txt")),
            None
        );
    }

    #[test]
    fn workspace_context_maps_virtual_workspace_root_across_all_platforms() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut ctx = super::WorkspaceContext::new(dir.path()).expect("workspace ctx");
        std::fs::create_dir_all(dir.path().join("sub")).expect("mkdir sub");
        let sub_abs = ctx.cd("sub").expect("cd sub");
        assert!(sub_abs.ends_with("sub"));

        let resolved_file = ctx
            .resolve_path("/workspace/app_cfg.py")
            .expect("/workspace/app_cfg.py must resolve to workspace root");
        assert_eq!(resolved_file, ctx.root().join("app_cfg.py"));

        let resolved_root = ctx
            .resolve_path("/workspace")
            .expect("/workspace must resolve to workspace root");
        assert_eq!(resolved_root, ctx.root());

        assert!(ctx.resolve_path("/workspace/../escape.txt").is_err());
        assert!(ctx.resolve_path("/etc/passwd").is_err());
    }
}
