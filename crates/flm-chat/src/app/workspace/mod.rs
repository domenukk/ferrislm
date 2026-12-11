#![forbid(unsafe_code)]
//! Policy-sandboxed multi-root workspace filesystem service backing the File Browser.
//!
//! Every operation resolves paths through [`flm_agent::FsSandbox::resolve_sandboxed`] (the single canonical
//! resolver) so traversal and symlink escapes surface as [`crate::workspace::WorkspaceError::PathEscape`].
//! Writes are delegated to [`flm_agent::FileWriteTool`] to share its TOCTOU-hardened implementation.
//! Roots other than the app-local sandbox are persisted in
//! [`flm_config::workspace::WorkspaceRootsConfig`].

use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard},
    time::UNIX_EPOCH,
};

use base64::Engine;
use flm_agent::{FileWriteTool, FsSandbox, SandboxViolation, Tool, ToolError};
use flm_config::ConfigError;
pub use flm_config::workspace::{
    WorkspaceRootAccess, WorkspaceRootKind, WorkspaceRootRecord, WorkspaceRootsConfig,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::ChatError;

/// Identifier of the always-present app-local sandbox workspace root.
pub const SANDBOX_WORKSPACE_ROOT_ID: &str = "sandbox";

/// Display name of the app-local sandbox workspace root.
pub const SANDBOX_WORKSPACE_DISPLAY_NAME: &str = "Sandbox Workspace";

/// Default byte cap for a single file read when the caller passes `None`.
pub const DEFAULT_READ_MAX_BYTES: u64 = 1_048_576;

/// Hard byte cap for a single file read regardless of the caller's request.
pub const MAX_READ_MAX_BYTES: u64 = 16_777_216;

/// Number of digest hex characters used in derived root identifiers.
const ROOT_ID_DIGEST_HEX_CHARS: usize = 16;

/// Path separator used in workspace-relative paths.
const REL_PATH_SEPARATOR: char = '/';

/// Relative path denoting the root directory itself for the sandbox resolver.
const ROOT_SELF_PATH: &str = ".";

/// Bitmask isolating the leading 2 bits of a UTF-8 byte (`10xxxxxx` continuation check).
const UTF8_CONTINUATION_MASK: u8 = 0b1100_0000;

/// Bit pattern of a UTF-8 continuation byte (`10xxxxxx`).
const UTF8_CONTINUATION_TAG: u8 = 0b1000_0000;

/// Maximum continuation byte backoff when aligning a truncated slice to a UTF-8 codepoint boundary.
const MAX_UTF8_CONTINUATION_BACKOFF: usize = 3;

/// Version-control metadata directories hidden from workspace listings.
///
/// `flm-vcs` colocates a Jujutsu store (and, on desktop/Android, a Git store)
/// inside the sandbox root; users browse their files, not engine internals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VcsMetadataDir {
    /// Jujutsu store (`.jj/`, holds `flm_vcs::STATE_FILE_SUBPATH`).
    Jujutsu,
    /// Git store (`.git/`, or the `.git` file of a linked worktree).
    Git,
}

impl VcsMetadataDir {
    /// Every variant, for exhaustive matching by name.
    pub const ALL: [Self; 2] = [Self::Jujutsu, Self::Git];

    /// Directory entry name as it appears on disk.
    #[must_use]
    pub const fn dir_name(self) -> &'static str {
        match self {
            Self::Jujutsu => ".jj",
            Self::Git => ".git",
        }
    }
}

/// Internal workspace VCS advisory lock file hidden from user directory listings.
const VCS_SESSION_FLOCK_FILE: &str = ".vcs_session.flock";

/// Returns `true` when `name` is a VCS metadata entry that listings must hide.
#[must_use]
pub fn is_vcs_metadata_dir(name: &str) -> bool {
    name == VCS_SESSION_FLOCK_FILE || VcsMetadataDir::ALL.iter().any(|dir| dir.dir_name() == name)
}

/// MIME type reported for files without a recognised extension.
pub const MIME_APPLICATION_OCTET_STREAM: &str = "application/octet-stream";

/// MIME type reported for directories.
pub const MIME_INODE_DIRECTORY: &str = "inode/directory";

/// Extension → MIME table for File Browser previews.
const MIME_BY_EXTENSION: &[(&str, &str)] = &[
    ("md", "text/markdown"),
    ("markdown", "text/markdown"),
    ("txt", "text/plain"),
    ("log", "text/plain"),
    ("csv", "text/csv"),
    ("tsv", "text/tab-separated-values"),
    ("json", "application/json"),
    ("toml", "application/toml"),
    ("yaml", "application/yaml"),
    ("yml", "application/yaml"),
    ("xml", "application/xml"),
    ("html", "text/html"),
    ("htm", "text/html"),
    ("css", "text/css"),
    ("js", "text/javascript"),
    ("ts", "text/x-typescript"),
    ("py", "text/x-python"),
    ("rs", "text/rust"),
    ("dart", "text/x-dart"),
    ("kt", "text/x-kotlin"),
    ("swift", "text/x-swift"),
    ("sh", "application/x-sh"),
    ("wgsl", "text/wgsl"),
    ("svg", "image/svg+xml"),
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("gif", "image/gif"),
    ("webp", "image/webp"),
    ("pdf", "application/pdf"),
    ("wav", "audio/wav"),
    ("mp3", "audio/mpeg"),
    ("mp4", "video/mp4"),
    ("zip", "application/zip"),
    ("safetensors", "application/octet-stream"),
];

/// MIME prefix identifying textual payloads.
const MIME_TEXT_PREFIX: &str = "text/";

/// Non-`text/*` MIME types that are still delivered as UTF-8 text when valid.
const TEXTUAL_APPLICATION_MIMES: &[&str] = &[
    "application/json",
    "application/toml",
    "application/yaml",
    "application/xml",
    "application/x-sh",
    "image/svg+xml",
];

/// Process-wide lock serialising read-modify-write cycles on the root registry file.
static REGISTRY_LOCK: Mutex<()> = Mutex::new(());

/// Serialisable arguments for [`FileWriteTool`], field-compatible with
/// [`flm_agent::tools::FileWriteArgs`] (which only derives `Deserialize`).
#[derive(Debug, Serialize)]
struct FileWriteToolArgs {
    path: String,
    content: String,
    append: bool,
    overwrite: bool,
}

/// Typed failure taxonomy of workspace operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
#[serde(tag = "error", content = "details", rename_all = "snake_case")]
pub enum WorkspaceError {
    /// No root with the given identifier is registered.
    #[error("workspace root not found: '{root_id}'")]
    RootNotFound {
        /// Requested root identifier.
        root_id: String,
    },
    /// The root exists in the registry but its location is not currently reachable.
    #[error("workspace root '{root_id}' unavailable at '{location}': {reason}")]
    RootUnavailable {
        /// Root identifier.
        root_id: String,
        /// Registered location.
        location: String,
        /// Detailed reason.
        reason: String,
    },
    /// The root is a platform document tree that only the platform layer can walk.
    #[error("workspace root '{root_id}' is a platform document tree and cannot be walked by Rust")]
    RootNotWalkable {
        /// Root identifier.
        root_id: String,
    },
    /// The root grant does not permit writes.
    #[error("workspace root '{root_id}' is read-only")]
    RootReadOnly {
        /// Root identifier.
        root_id: String,
    },
    /// The relative path escapes the root (traversal or symlink).
    #[error("path '{rel_path}' escapes workspace root '{root_id}': {reason}")]
    PathEscape {
        /// Root identifier.
        root_id: String,
        /// Offending relative path.
        rel_path: String,
        /// Resolver diagnostic.
        reason: String,
    },
    /// The relative path is malformed (empty, NUL byte, or otherwise unusable).
    #[error("invalid workspace path '{rel_path}': {reason}")]
    InvalidPath {
        /// Offending relative path.
        rel_path: String,
        /// Detailed reason.
        reason: String,
    },
    /// Target does not exist.
    #[error("workspace entry not found: '{rel_path}'")]
    NotFound {
        /// Relative path.
        rel_path: String,
    },
    /// Target is not a directory.
    #[error("workspace entry is not a directory: '{rel_path}'")]
    NotADirectory {
        /// Relative path.
        rel_path: String,
    },
    /// Target is not a regular file.
    #[error("workspace entry is not a regular file: '{rel_path}'")]
    NotAFile {
        /// Relative path.
        rel_path: String,
    },
    /// Target already exists.
    #[error("workspace entry already exists: '{rel_path}'")]
    AlreadyExists {
        /// Relative path.
        rel_path: String,
    },
    /// Underlying filesystem error.
    #[error("workspace IO error at '{rel_path}': {message}")]
    Io {
        /// Relative path.
        rel_path: String,
        /// OS error message.
        message: String,
    },
    /// Root registry persistence failure.
    #[error("workspace root registry error: {details}")]
    Registry {
        /// Diagnostic details.
        details: String,
    },
    /// A root location rejected at registration time.
    #[error("invalid workspace root '{path_or_uri}': {reason}")]
    InvalidRoot {
        /// Offending location.
        path_or_uri: String,
        /// Detailed reason.
        reason: String,
    },
    /// Internal runtime failure (uninitialised app, panic, join error).
    #[error("workspace internal error: {details}")]
    Internal {
        /// Diagnostic details.
        details: String,
    },
}

impl From<ConfigError> for WorkspaceError {
    fn from(err: ConfigError) -> Self {
        Self::Registry {
            details: err.to_string(),
        }
    }
}

impl From<ChatError> for WorkspaceError {
    fn from(err: ChatError) -> Self {
        Self::Internal {
            details: err.to_string(),
        }
    }
}

/// One browsable root exposed to the UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceRoot {
    /// Stable identifier.
    pub id: String,
    /// Root kind.
    pub kind: WorkspaceRootKind,
    /// How the root is reached.
    pub access: WorkspaceRootAccess,
    /// Human readable label.
    pub display_name: String,
    /// Absolute path or platform document tree URI.
    pub path_or_uri: String,
    /// Effective writability (grant and filesystem permission bits).
    pub writable: bool,
}

/// One directory entry inside a root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceEntry {
    /// File or directory name.
    pub name: String,
    /// Path relative to the root using `/` separators.
    pub rel_path: String,
    /// Whether the entry is a directory.
    pub is_dir: bool,
    /// Size in bytes (`0` for directories).
    pub size_bytes: u64,
    /// Last modification time in Unix milliseconds when the filesystem reports one.
    pub modified_at_ms: Option<u64>,
    /// MIME type inferred from the extension.
    pub mime: String,
}

/// Content of a read file, delivered as text when it is valid UTF-8 of a textual MIME type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceFileContent {
    /// UTF-8 text payload for textual files.
    pub text: Option<String>,
    /// Base64 payload for binary files.
    pub bytes_base64: Option<String>,
    /// Whether the payload was cut at the byte cap.
    pub truncated: bool,
    /// MIME type inferred from the extension.
    pub mime: String,
}

/// Infers the MIME type of a file name from its extension.
#[must_use]
pub fn mime_for_name(name: &str) -> String {
    let ext = Path::new(name)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map(str::to_ascii_lowercase);
    ext.and_then(|ext| {
        MIME_BY_EXTENSION
            .iter()
            .find(|(candidate, _)| *candidate == ext)
            .map(|(_, mime)| (*mime).to_owned())
    })
    .unwrap_or_else(|| MIME_APPLICATION_OCTET_STREAM.to_owned())
}

/// Whether a MIME type is delivered as text when the bytes are valid UTF-8.
#[must_use]
pub fn is_textual_mime(mime: &str) -> bool {
    mime.starts_with(MIME_TEXT_PREFIX) || TEXTUAL_APPLICATION_MIMES.contains(&mime)
}

/// Derives the stable identifier of a registered root from its kind and location.
#[must_use]
pub fn derive_root_id(kind: WorkspaceRootKind, path_or_uri: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(kind.as_str().as_bytes());
    hasher.update([0u8]);
    hasher.update(path_or_uri.as_bytes());
    let digest = crate::hex::encode_lower(&hasher.finalize());
    let short: String = digest.chars().take(ROOT_ID_DIGEST_HEX_CHARS).collect();
    format!("{}-{short}", kind.as_str())
}

/// Multi-root sandboxed filesystem service.
#[derive(Debug, Clone)]
pub struct WorkspaceService {
    sandbox_root: PathBuf,
    registry_path: PathBuf,
}

struct ResolvedRoot {
    root: WorkspaceRoot,
    sandbox: FsSandbox,
}

impl WorkspaceService {
    /// Creates a service over an explicit sandbox root and registry file, creating the root.
    ///
    /// # Errors
    /// Returns [`WorkspaceError::Io`] when the sandbox root cannot be created.
    pub fn new(
        sandbox_root: impl AsRef<Path>,
        registry_path: PathBuf,
    ) -> Result<Self, WorkspaceError> {
        let sandbox_ref = sandbox_root.as_ref();
        fs::create_dir_all(sandbox_ref).map_err(|err| WorkspaceError::Io {
            rel_path: sandbox_ref.display().to_string(),
            message: err.to_string(),
        })?;
        let canonical_sandbox =
            flm_config::security::canonicalize_clean(sandbox_ref).map_err(|err| {
                WorkspaceError::Io {
                    rel_path: sandbox_ref.display().to_string(),
                    message: err.to_string(),
                }
            })?;
        Ok(Self {
            sandbox_root: canonical_sandbox,
            registry_path,
        })
    }

    /// Creates the service for an app store directory, matching the `init_app` sandbox layout
    /// (`store_dir/flm_workspace`) used by the agent `file_*` tools.
    ///
    /// # Errors
    /// Returns [`WorkspaceError::Io`] when the sandbox root cannot be created.
    pub fn for_store_dir(store_dir: &Path) -> Result<Self, WorkspaceError> {
        Self::new(
            store_dir.join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME),
            WorkspaceRootsConfig::path_in(store_dir),
        )
    }

    /// Canonical sandbox workspace directory.
    #[must_use]
    pub fn sandbox_root(&self) -> &Path {
        &self.sandbox_root
    }

    fn lock_registry() -> MutexGuard<'static, ()> {
        match REGISTRY_LOCK.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn sandbox_workspace_root(&self) -> WorkspaceRoot {
        WorkspaceRoot {
            id: SANDBOX_WORKSPACE_ROOT_ID.to_owned(),
            kind: WorkspaceRootKind::SandboxWorkspace,
            access: WorkspaceRootAccess::NativeFs,
            display_name: SANDBOX_WORKSPACE_DISPLAY_NAME.to_owned(),
            path_or_uri: self.sandbox_root.display().to_string(),
            writable: !path_is_readonly(&self.sandbox_root),
        }
    }

    fn root_from_record(record: &WorkspaceRootRecord) -> WorkspaceRoot {
        let access = record.access();
        let writable = match access {
            WorkspaceRootAccess::NativeFs => {
                record.writable && !path_is_readonly(Path::new(&record.path_or_uri))
            }
            WorkspaceRootAccess::PlatformDocumentTree => record.writable,
        };
        WorkspaceRoot {
            id: record.id.clone(),
            kind: record.kind,
            access,
            display_name: record.display_name.clone(),
            path_or_uri: record.path_or_uri.clone(),
            writable,
        }
    }

    /// Lists the sandbox root followed by every registered root.
    ///
    /// # Errors
    /// Returns [`WorkspaceError::Registry`] when the registry file is unreadable.
    pub fn roots(&self) -> Result<Vec<WorkspaceRoot>, WorkspaceError> {
        let registry = {
            let _guard = Self::lock_registry();
            WorkspaceRootsConfig::load(&self.registry_path)?
        };
        let mut roots = Vec::with_capacity(registry.roots.len().saturating_add(1));
        roots.push(self.sandbox_workspace_root());
        roots.extend(registry.roots.iter().map(Self::root_from_record));
        Ok(roots)
    }

    /// Registers (or refreshes) a root and persists the registry.
    ///
    /// Native paths must be existing directories; `content://` trees are stored as-is because
    /// only the platform layer can validate them.
    ///
    /// # Errors
    /// Returns [`WorkspaceError::InvalidRoot`] for unusable locations and
    /// [`WorkspaceError::Registry`] on persistence failures.
    pub fn register_root(
        &self,
        kind: WorkspaceRootKind,
        path_or_uri: &str,
        display_name: &str,
        writable: bool,
    ) -> Result<WorkspaceRoot, WorkspaceError> {
        if kind == WorkspaceRootKind::SandboxWorkspace {
            return Err(WorkspaceError::InvalidRoot {
                path_or_uri: path_or_uri.to_owned(),
                reason: "the sandbox workspace is implicit and cannot be registered".to_owned(),
            });
        }
        let trimmed_name = display_name.trim();
        if trimmed_name.is_empty() {
            return Err(WorkspaceError::InvalidRoot {
                path_or_uri: path_or_uri.to_owned(),
                reason: "display name must not be empty".to_owned(),
            });
        }
        let location = match WorkspaceRootAccess::classify(path_or_uri) {
            WorkspaceRootAccess::PlatformDocumentTree => path_or_uri.to_owned(),
            WorkspaceRootAccess::NativeFs => {
                let canonical = flm_config::security::canonicalize_clean(Path::new(path_or_uri))
                    .map_err(|err| WorkspaceError::InvalidRoot {
                        path_or_uri: path_or_uri.to_owned(),
                        reason: format!("cannot canonicalize: {err}"),
                    })?;
                if !canonical.is_dir() {
                    return Err(WorkspaceError::InvalidRoot {
                        path_or_uri: path_or_uri.to_owned(),
                        reason: "not a directory".to_owned(),
                    });
                }
                let sandbox_canonical = self.sandbox_root.canonicalize().map_err(|err| {
                    WorkspaceError::InvalidRoot {
                        path_or_uri: path_or_uri.to_owned(),
                        reason: format!("cannot canonicalize sandbox root: {err}"),
                    }
                })?;
                if canonical == self.sandbox_root || canonical == sandbox_canonical {
                    return Err(WorkspaceError::InvalidRoot {
                        path_or_uri: path_or_uri.to_owned(),
                        reason: "location is the implicit sandbox workspace".to_owned(),
                    });
                }
                canonical.display().to_string()
            }
        };
        let record = WorkspaceRootRecord {
            id: derive_root_id(kind, &location),
            kind,
            display_name: trimmed_name.to_owned(),
            path_or_uri: location,
            writable,
        };
        let _guard = Self::lock_registry();
        let mut registry = WorkspaceRootsConfig::load(&self.registry_path)?;
        let inserted = registry.upsert(record.clone());
        tracing::debug!(root_id = %record.id, inserted, "workspace root registered");
        registry.save(&self.registry_path)?;
        Ok(Self::root_from_record(&record))
    }

    /// Removes a registered root from the registry.
    ///
    /// # Errors
    /// Returns [`WorkspaceError::RootNotFound`] for unknown or implicit roots.
    pub fn unregister_root(&self, root_id: &str) -> Result<(), WorkspaceError> {
        if root_id == SANDBOX_WORKSPACE_ROOT_ID {
            return Err(WorkspaceError::RootNotFound {
                root_id: root_id.to_owned(),
            });
        }
        let _guard = Self::lock_registry();
        let mut registry = WorkspaceRootsConfig::load(&self.registry_path)?;
        if !registry.remove(root_id) {
            return Err(WorkspaceError::RootNotFound {
                root_id: root_id.to_owned(),
            });
        }
        registry.save(&self.registry_path)?;
        Ok(())
    }

    fn resolve_root(&self, root_id: &str) -> Result<ResolvedRoot, WorkspaceError> {
        let root = if root_id == SANDBOX_WORKSPACE_ROOT_ID {
            fs::create_dir_all(&self.sandbox_root).map_err(|err| WorkspaceError::Io {
                rel_path: self.sandbox_root.display().to_string(),
                message: err.to_string(),
            })?;
            self.sandbox_workspace_root()
        } else {
            let registry = {
                let _guard = Self::lock_registry();
                WorkspaceRootsConfig::load(&self.registry_path)?
            };
            let record = registry
                .find(root_id)
                .ok_or_else(|| WorkspaceError::RootNotFound {
                    root_id: root_id.to_owned(),
                })?;
            if record.access() == WorkspaceRootAccess::PlatformDocumentTree {
                return Err(WorkspaceError::RootNotWalkable {
                    root_id: root_id.to_owned(),
                });
            }
            Self::root_from_record(record)
        };
        let sandbox =
            FsSandbox::new(&root.path_or_uri).map_err(|err| WorkspaceError::RootUnavailable {
                root_id: root_id.to_owned(),
                location: root.path_or_uri.clone(),
                reason: err.to_string(),
            })?;
        Ok(ResolvedRoot { root, sandbox })
    }

    fn resolve_entry(
        resolved: &ResolvedRoot,
        rel_path: &str,
    ) -> Result<(String, PathBuf), WorkspaceError> {
        let normalized = normalize_rel_path(rel_path);
        let query = if normalized.is_empty() {
            ROOT_SELF_PATH
        } else {
            normalized.as_str()
        };
        let absolute = resolved
            .sandbox
            .resolve_sandboxed(query)
            .map_err(|err| map_sandbox_violation(&resolved.root.id, rel_path, err))?;
        Ok((normalized, absolute))
    }

    /// Lists the entries of a directory inside a root, sorted directories-first by name.
    ///
    /// # Errors
    /// Returns typed [`WorkspaceError`] variants for missing roots, escapes, and IO failures.
    pub fn list_dir(
        &self,
        root_id: &str,
        rel_path: &str,
    ) -> Result<Vec<WorkspaceEntry>, WorkspaceError> {
        let resolved = self.resolve_root(root_id)?;
        let (normalized, absolute) = Self::resolve_entry(&resolved, rel_path)?;
        let meta = symlink_metadata_or_not_found(&absolute, &normalized)?;
        if !meta.is_dir() {
            return Err(WorkspaceError::NotADirectory {
                rel_path: normalized,
            });
        }
        let read_dir = fs::read_dir(&absolute).map_err(|err| WorkspaceError::Io {
            rel_path: normalized.clone(),
            message: err.to_string(),
        })?;
        let mut entries = Vec::new();
        for dir_entry in read_dir {
            let dir_entry = dir_entry.map_err(|err| WorkspaceError::Io {
                rel_path: normalized.clone(),
                message: err.to_string(),
            })?;
            let name = dir_entry.file_name().to_string_lossy().into_owned();
            if is_vcs_metadata_dir(&name) {
                continue;
            }
            let entry_rel = join_rel_path(&normalized, &name);
            let entry_meta = match dir_entry.metadata() {
                Ok(meta) => meta,
                Err(err) => {
                    tracing::debug!(error = %err, entry = %entry_rel, "skipping unreadable entry");
                    continue;
                }
            };
            entries.push(entry_from_metadata(name, entry_rel, &entry_meta));
        }
        entries.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
        Ok(entries)
    }

    /// Reads a file inside a root, capped at `max_bytes` (default [`DEFAULT_READ_MAX_BYTES`],
    /// hard cap [`MAX_READ_MAX_BYTES`]).
    ///
    /// # Errors
    /// Returns typed [`WorkspaceError`] variants for missing roots, escapes, and IO failures.
    pub fn read_file(
        &self,
        root_id: &str,
        rel_path: &str,
        max_bytes: Option<u64>,
    ) -> Result<WorkspaceFileContent, WorkspaceError> {
        let resolved = self.resolve_root(root_id)?;
        let (normalized, absolute) = Self::resolve_entry(&resolved, rel_path)?;
        let meta = symlink_metadata_or_not_found(&absolute, &normalized)?;
        if meta.file_type().is_symlink() {
            return Err(WorkspaceError::PathEscape {
                root_id: root_id.to_owned(),
                rel_path: normalized,
                reason: "target became a symlink after resolution".to_owned(),
            });
        }
        if !meta.is_file() {
            return Err(WorkspaceError::NotAFile {
                rel_path: normalized,
            });
        }
        let cap = max_bytes
            .unwrap_or(DEFAULT_READ_MAX_BYTES)
            .min(MAX_READ_MAX_BYTES);
        let io_err = |err: std::io::Error| WorkspaceError::Io {
            rel_path: normalized.clone(),
            message: err.to_string(),
        };
        let mut file = fs::File::open(&absolute).map_err(io_err)?;
        let mut bytes = Vec::new();
        file.by_ref()
            .take(cap.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(io_err)?;
        let cap_len = usize::try_from(cap).map_err(|err| WorkspaceError::Internal {
            details: format!("read cap does not fit usize: {err}"),
        })?;
        let truncated = bytes.len() > cap_len;
        if truncated {
            let mut aligned_len = cap_len;
            while aligned_len > 0
                && (cap_len - aligned_len) < MAX_UTF8_CONTINUATION_BACKOFF
                && bytes
                    .get(aligned_len)
                    .is_some_and(|b| (b & UTF8_CONTINUATION_MASK) == UTF8_CONTINUATION_TAG)
            {
                aligned_len -= 1;
            }
            bytes.truncate(aligned_len);
        }
        verify_inside_root(&resolved, &absolute, &normalized)?;

        let mime = mime_for_name(&normalized);
        if is_textual_mime(&mime)
            && let Ok(text) = String::from_utf8(bytes.clone())
        {
            return Ok(WorkspaceFileContent {
                text: Some(text),
                bytes_base64: None,
                truncated,
                mime,
            });
        }
        Ok(WorkspaceFileContent {
            text: None,
            bytes_base64: Some(base64::engine::general_purpose::STANDARD.encode(&bytes)),
            truncated,
            mime,
        })
    }

    /// Writes (creates or replaces) a text file inside a writable root via [`FileWriteTool`].
    ///
    /// # Errors
    /// Returns [`WorkspaceError::RootReadOnly`] for read-only roots plus the usual typed variants.
    pub fn write_file(
        &self,
        root_id: &str,
        rel_path: &str,
        text: &str,
    ) -> Result<WorkspaceEntry, WorkspaceError> {
        let resolved = self.resolve_root(root_id)?;
        if !resolved.root.writable {
            return Err(WorkspaceError::RootReadOnly {
                root_id: root_id.to_owned(),
            });
        }
        let (normalized, absolute) = Self::resolve_entry(&resolved, rel_path)?;
        if normalized.is_empty() {
            return Err(WorkspaceError::InvalidPath {
                rel_path: rel_path.to_owned(),
                reason: "cannot write to the root directory itself".to_owned(),
            });
        }
        match fs::symlink_metadata(&absolute) {
            Ok(meta) if meta.is_dir() => {
                return Err(WorkspaceError::NotAFile {
                    rel_path: normalized,
                });
            }
            Ok(existing_meta) => match fs::read(&absolute) {
                Ok(existing_bytes) => {
                    if existing_bytes == text.as_bytes() {
                        let name = file_name_of(&normalized);
                        return Ok(entry_from_metadata(name, normalized, &existing_meta));
                    }
                    let total_lines = existing_bytes.split(|&b| b == b'\n').count().max(1);
                    let actor = resolved
                        .sandbox
                        .effective_actor(flm_agent::names::TOOL_NAME_FILE_WRITE);
                    let read_event = resolved.sandbox.ledger().record_read(
                        &normalized,
                        &existing_bytes,
                        1,
                        total_lines,
                        total_lines,
                        actor,
                    );
                    tracing::trace!(?read_event, "recorded pre-overwrite read in sandbox ledger");
                }
                Err(err) => {
                    tracing::debug!(error = %err, path = %absolute.display(), "Failed reading existing file before overwrite");
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(WorkspaceError::Io {
                    rel_path: normalized,
                    message: err.to_string(),
                });
            }
        }
        let args = FileWriteToolArgs {
            path: normalized.clone(),
            content: text.to_owned(),
            append: false,
            overwrite: true,
        };
        let args_json = serde_json::to_value(&args).map_err(|err| WorkspaceError::Internal {
            details: format!("failed encoding file_write arguments: {err}"),
        })?;
        FileWriteTool::new(resolved.sandbox)
            .execute_sync(&args_json)
            .map_err(|err| map_tool_error(root_id, &normalized, err))?;
        let meta = symlink_metadata_or_not_found(&absolute, &normalized)?;
        let name = file_name_of(&normalized);
        Ok(entry_from_metadata(name, normalized, &meta))
    }

    /// Deletes a file or directory tree inside a writable root.
    ///
    /// # Errors
    /// Returns [`WorkspaceError::InvalidPath`] when targeting the root itself plus the usual
    /// typed variants.
    pub fn delete(&self, root_id: &str, rel_path: &str) -> Result<(), WorkspaceError> {
        let resolved = self.resolve_root(root_id)?;
        if !resolved.root.writable {
            return Err(WorkspaceError::RootReadOnly {
                root_id: root_id.to_owned(),
            });
        }
        let (normalized, absolute) = Self::resolve_entry(&resolved, rel_path)?;
        if normalized.is_empty() {
            return Err(WorkspaceError::InvalidPath {
                rel_path: rel_path.to_owned(),
                reason: "cannot delete the root directory itself".to_owned(),
            });
        }
        let meta = symlink_metadata_or_not_found(&absolute, &normalized)?;
        let io_err = |err: std::io::Error| WorkspaceError::Io {
            rel_path: normalized.clone(),
            message: err.to_string(),
        };
        if meta.is_dir() {
            fs::remove_dir_all(&absolute).map_err(io_err)
        } else {
            fs::remove_file(&absolute).map_err(io_err)
        }
    }

    /// Creates a directory (and missing parents) inside a writable root.
    ///
    /// # Errors
    /// Returns [`WorkspaceError::AlreadyExists`] when the target exists plus the usual typed
    /// variants.
    pub fn mkdir(&self, root_id: &str, rel_path: &str) -> Result<WorkspaceEntry, WorkspaceError> {
        let resolved = self.resolve_root(root_id)?;
        if !resolved.root.writable {
            return Err(WorkspaceError::RootReadOnly {
                root_id: root_id.to_owned(),
            });
        }
        let (normalized, absolute) = Self::resolve_entry(&resolved, rel_path)?;
        if normalized.is_empty() {
            return Err(WorkspaceError::InvalidPath {
                rel_path: rel_path.to_owned(),
                reason: "directory name must not be empty".to_owned(),
            });
        }
        if fs::symlink_metadata(&absolute).is_ok_and(|meta| meta.is_dir() || meta.is_file()) {
            return Err(WorkspaceError::AlreadyExists {
                rel_path: normalized,
            });
        }
        fs::create_dir_all(&absolute).map_err(|err| WorkspaceError::Io {
            rel_path: normalized.clone(),
            message: err.to_string(),
        })?;
        verify_inside_root(&resolved, &absolute, &normalized)?;
        let meta = symlink_metadata_or_not_found(&absolute, &normalized)?;
        let name = file_name_of(&normalized);
        Ok(entry_from_metadata(name, normalized, &meta))
    }
}

fn path_is_readonly(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.permissions().readonly())
}

/// Strips leading/trailing separators and collapses repeated separators.
fn normalize_rel_path(rel_path: &str) -> String {
    rel_path
        .split(REL_PATH_SEPARATOR)
        .filter(|segment| !segment.is_empty() && *segment != ROOT_SELF_PATH)
        .collect::<Vec<_>>()
        .join(&REL_PATH_SEPARATOR.to_string())
}

fn join_rel_path(parent: &str, name: &str) -> String {
    if parent.is_empty() {
        name.to_owned()
    } else {
        format!("{parent}{REL_PATH_SEPARATOR}{name}")
    }
}

fn file_name_of(rel_path: &str) -> String {
    rel_path
        .rsplit(REL_PATH_SEPARATOR)
        .next()
        .map_or_else(|| rel_path.to_owned(), str::to_owned)
}

fn modified_ms(meta: &fs::Metadata) -> Option<u64> {
    let modified = match meta.modified() {
        Ok(modified) => modified,
        Err(err) => {
            tracing::debug!(error = %err, "modification time unavailable on this filesystem");
            return None;
        }
    };
    let since_epoch = match modified.duration_since(UNIX_EPOCH) {
        Ok(since_epoch) => since_epoch,
        Err(err) => {
            tracing::debug!(error = %err, "modification time predates the Unix epoch");
            return None;
        }
    };
    match u64::try_from(since_epoch.as_millis()) {
        Ok(millis) => Some(millis),
        Err(err) => {
            tracing::debug!(error = %err, "modification time does not fit u64 milliseconds");
            None
        }
    }
}

mod workspace_tail;
use workspace_tail::{
    entry_from_metadata, map_sandbox_violation, map_tool_error, symlink_metadata_or_not_found,
    verify_inside_root,
};

#[cfg(test)]
mod tests {
    use super::{SANDBOX_WORKSPACE_ROOT_ID, WorkspaceService};

    #[test]
    fn test_read_file_utf8_boundary_truncation_preserves_text_classification() {
        let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir failed: {e}"));
        let service = WorkspaceService::for_store_dir(tmp.path())
            .unwrap_or_else(|e| panic!("for_store_dir failed: {e}"));

        // "ab🦀cd": 'a' (1B), 'b' (1B), '🦀' (4B at indices 2..6), 'c' (1B), 'd' (1B).
        let content = "ab🦀cd";
        service
            .write_file(SANDBOX_WORKSPACE_ROOT_ID, "emoji.txt", content)
            .unwrap_or_else(|e| panic!("write_file failed: {e}"));

        // Truncate at 3, 4, and 5 bytes (all inside the 4-byte '🦀' UTF-8 sequence).
        for cap in [3_u64, 4, 5] {
            let res = service
                .read_file(SANDBOX_WORKSPACE_ROOT_ID, "emoji.txt", Some(cap))
                .unwrap_or_else(|e| panic!("read_file cap={cap} failed: {e}"));
            assert!(res.truncated);
            assert_eq!(
                res.text.as_deref(),
                Some("ab"),
                "cap={cap} mid-codepoint truncation must back up to valid UTF-8 boundary 'ab'"
            );
            assert!(res.bytes_base64.is_none());
        }

        // Truncate at 6 bytes (exact end of '🦀').
        let res6 = service
            .read_file(SANDBOX_WORKSPACE_ROOT_ID, "emoji.txt", Some(6))
            .unwrap_or_else(|e| panic!("read_file cap=6 failed: {e}"));
        assert!(res6.truncated);
        assert_eq!(res6.text.as_deref(), Some("ab🦀"));
        assert!(res6.bytes_base64.is_none());
    }

    #[test]
    fn test_write_file_overwrites_existing_file_on_subsequent_saves() {
        let tmp = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir failed: {e}"));
        let service = WorkspaceService::for_store_dir(tmp.path())
            .unwrap_or_else(|e| panic!("for_store_dir failed: {e}"));

        let entry1 = service
            .write_file(SANDBOX_WORKSPACE_ROOT_ID, "hello.py", "")
            .unwrap_or_else(|e| panic!("initial write_file failed: {e}"));
        assert_eq!(entry1.size_bytes, 0);

        let entry2 = service
            .write_file(SANDBOX_WORKSPACE_ROOT_ID, "hello.py", "print(42)\n")
            .unwrap_or_else(|e| panic!("second write_file (save overwrite) failed: {e}"));
        assert_eq!(entry2.size_bytes, 10);

        // Idempotent re-save of identical content (e.g. clicking Save & Run again) must succeed.
        let entry3 = service
            .write_file(SANDBOX_WORKSPACE_ROOT_ID, "hello.py", "print(42)\n")
            .unwrap_or_else(|e| panic!("idempotent re-save of identical content failed: {e}"));
        assert_eq!(entry3.size_bytes, 10);

        let read_back = service
            .read_file(SANDBOX_WORKSPACE_ROOT_ID, "hello.py", None)
            .unwrap_or_else(|e| panic!("read_file after overwrite failed: {e}"));
        assert_eq!(read_back.text.as_deref(), Some("print(42)\n"));
    }
}
