//! Virtual filesystem (`BoxVfs`), execution environment (`BoxEnv`), and `InMemoryBoxVfs`.

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::vfs_backends::{BrowserLocalDirVfs, IosSecurityScopedVfs, OsBoxVfs};

/// Default POSIX root directory path.
pub const DEFAULT_ROOT_PATH: &str = "/workspace";
/// Root slash separator string.
pub const ROOT_SLASH: &str = "/";
/// Path component separator character.
pub const PATH_SEP_CHAR: char = '/';
/// Current directory path component.
pub const CURRENT_DIR_COMPONENT: &str = ".";
/// Parent directory path component.
pub const PARENT_DIR_COMPONENT: &str = "..";
/// Default fallback modification timestamp in milliseconds since Unix epoch when clock is unavailable.
pub const DEFAULT_TIMESTAMP_MS: u64 = 0;
/// Number of milliseconds per second.
pub const MS_PER_SECOND: u64 = 1000;
/// Exit code indicating successful command execution.
pub const EXIT_CODE_SUCCESS: i32 = 0;
/// Exit code indicating general command failure.
pub const EXIT_CODE_ERROR: i32 = 1;

/// Returns the current wall-clock Unix timestamp in milliseconds.
#[must_use]
pub fn current_unix_timestamp_ms() -> u64 {
    crate::host_probes::now_epoch_ms()
}

/// Errors produced by `BoxVfs`, `BoxEnv`, POSIX applets, or `CommandSafetyPolicy`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
pub enum BoxError {
    /// Requested file or directory does not exist.
    #[error("path not found: '{path}'")]
    PathNotFound {
        /// Virtual or host path that was not found.
        path: String,
    },
    /// Access to the target path was denied by sandbox or container boundaries.
    #[error("permission denied for '{path}': {reason}")]
    PermissionDenied {
        /// Target path that was rejected.
        path: String,
        /// Explanation of why access was denied.
        reason: String,
    },
    /// File or directory already exists when exclusive creation was requested.
    #[error("path already exists: '{path}'")]
    AlreadyExists {
        /// Existing path.
        path: String,
    },
    /// Operation expected a directory, but found a regular file.
    #[error("not a directory: '{path}'")]
    NotADirectory {
        /// Path that is not a directory.
        path: String,
    },
    /// Operation expected a regular file, but found a directory.
    #[error("is a directory: '{path}'")]
    IsADirectory {
        /// Path that is a directory.
        path: String,
    },
    /// Path syntax or traversal violated VFS normalization rules.
    #[error("invalid path '{path}': {reason}")]
    InvalidPath {
        /// Raw path string.
        path: String,
        /// Normalization failure reason.
        reason: String,
    },
    /// Invalid command flag or argument supplied to a POSIX applet.
    #[error("applet '{applet}' invalid argument: {detail}")]
    InvalidArgument {
        /// Name of the POSIX applet.
        applet: String,
        /// Diagnostic detail.
        detail: String,
    },
    /// Unified diff patch failed to apply cleanly to the target file.
    #[error("patch rejected for '{path}' at hunk {hunk_index}: {reason}")]
    PatchRejected {
        /// Target file path.
        path: String,
        /// Zero-based index of the failing diff hunk.
        hunk_index: usize,
        /// Diagnostic reason for the hunk mismatch.
        reason: String,
    },
    /// Command was blocked by `CommandSafetyPolicy`.
    #[error("safety policy violation for '{command}': {reason}")]
    SafetyPolicyViolation {
        /// Command line that was rejected.
        command: String,
        /// Policy violation explanation.
        reason: String,
    },
    /// User interactively denied approval via `UserApprovalBroker`.
    #[error("user denied approval for command: '{command}'")]
    ApprovalDenied {
        /// Command line that was denied.
        command: String,
    },
    /// Virtual or network HTTP request failed in `wget`/`curl`.
    #[error("HTTP request failed for '{url}': {reason}")]
    HttpError {
        /// Target URL.
        url: String,
        /// Error detail.
        reason: String,
    },
    /// Underlying filesystem or lock error.
    #[error("I/O error on '{path}': {detail}")]
    IoError {
        /// Path associated with the failure.
        path: String,
        /// Diagnostic error detail.
        detail: String,
    },
}

/// Kind of node stored in a [`BoxVfs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VfsNodeKind {
    /// Regular byte file.
    File,
    /// Directory entry.
    Directory,
}

/// Metadata describing a file or directory in [`BoxVfs`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VfsMetadata {
    /// Canonical VFS path.
    pub path: String,
    /// File or directory node kind.
    pub kind: VfsNodeKind,
    /// Size in bytes (0 for directories).
    pub size_bytes: u64,
    /// Last modification time in milliseconds since Unix epoch.
    pub modified_unix_ms: u64,
}

/// Single entry returned by [`BoxVfs::list_dir`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VfsDirEntry {
    /// Basename of the entry.
    pub name: String,
    /// Full canonical VFS path of the entry.
    pub path: String,
    /// Node kind (`File` or `Directory`).
    pub kind: VfsNodeKind,
    /// File size in bytes.
    pub size_bytes: u64,
}

impl VfsDirEntry {
    /// Returns `true` when this directory entry is a directory (`VfsNodeKind::Directory`).
    #[must_use]
    pub const fn is_dir(&self) -> bool {
        matches!(self.kind, VfsNodeKind::Directory)
    }
}

/// Standard streams and exit status produced by an applet or shell pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandOutput {
    /// Captured standard output text.
    pub stdout: String,
    /// Captured standard error text.
    pub stderr: String,
    /// Process/applet exit status (`0` = success).
    pub exit_code: i32,
}

impl CommandOutput {
    /// Constructs a successful `CommandOutput` with the provided `stdout`.
    #[must_use]
    pub const fn success(stdout: String) -> Self {
        Self {
            stdout,
            stderr: String::new(),
            exit_code: EXIT_CODE_SUCCESS,
        }
    }

    /// Constructs a failed `CommandOutput` with the provided `stderr` and `exit_code`.
    #[must_use]
    pub const fn error(stderr: String, exit_code: i32) -> Self {
        Self {
            stdout: String::new(),
            stderr,
            exit_code,
        }
    }

    /// Returns `true` when `exit_code == 0`.
    #[must_use]
    pub const fn is_success(&self) -> bool {
        self.exit_code == EXIT_CODE_SUCCESS
    }
}

/// Default maximum output size in bytes for a single `flm-box` pipeline (16 KiB).
pub const DEFAULT_MAX_BOX_OUTPUT_BYTES: usize = 16 * 1024;
/// Default maximum number of files visited by a recursive `flm-box` walk (`rg`, `grep -r`, `find`, `fd`, `tree`, `du`).
pub const DEFAULT_MAX_WALK_FILES: usize = 10_000;
/// Default maximum wall-clock duration in milliseconds for a recursive `flm-box` walk (15 seconds).
pub const DEFAULT_MAX_WALK_DURATION_MS: u64 = 15_000;
/// Hard upper ceiling in milliseconds for any recursive walk (60 seconds / 1 minute).
pub const MAX_WALK_DURATION_CEILING_MS: u64 = 60_000;

/// Pluggable handler for executing specialized runtimes (`python`/`python3` via `monty`, `jj` via `flm-vcs`)
/// inside a [`BoxVfs`] pipeline.
pub trait BoxCommandHandler: Send + Sync + fmt::Debug {
    /// Returns `true` if this handler supports `applet` (e.g., `"python"`, `"python3"`, `"jj"`).
    fn supports(&self, applet: &str) -> bool;

    /// Executes `applet` with `args` over `vfs` and `env`.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] on fatal policy or I/O failure.
    fn execute(
        &self,
        applet: &str,
        args: &[String],
        vfs: &dyn BoxVfs,
        env: &mut BoxEnv,
    ) -> Result<CommandOutput, BoxError>;
}

const fn default_sandboxed_true() -> bool {
    true
}

/// Applets disabled in [`crate::BoxExecutionMode::Sandboxed`] across all platforms.
///
/// Prevents raw TCP socket scanning (`nc`, `netcat`, `lsof`) and background daemon escape (`nohup`, `nice`).
pub const SANDBOX_DISABLED_APPLETS: &[&str] = &["nc", "netcat", "lsof", "nohup", "nice"];

/// Applets hidden and disabled by default on Apple iOS / iPadOS (`BoxPlatformProfile::IosAppStore`).
///
/// Complies with Apple App Store Review Guideline 2.5.2 unless unlocked via `--features ios-extended-applets`
/// or [`BoxEnv::with_ios_extended_applets`].
pub const IOS_RESTRICTED_APPLETS: &[&str] = &[
    "nc", "netcat", "lsof", "nohup", "nice", "kill", "fg", "bg", "jobs", "ps", "chmod", "ln",
    "wget", "curl",
];

/// Target platform and sandboxing profile governing which `flm-box` applets and host
/// telemetry/process primitives are exposed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoxPlatformProfile {
    /// Unsandboxed host CLI / `argv[0]` symlink execution on Linux, macOS, and Windows.
    HostUnrestricted,
    /// Sandboxed workspace jail on Desktop (Linux, macOS, Windows) and Android.
    DesktopSandbox,
    /// Apple iOS / iPadOS App Store strict profile (`IosSecurityScopedVfs` or `cfg!(target_os = "ios")`).
    IosAppStore,
    /// Browser WebAssembly (`wasm32-unknown-unknown` / `BrowserLocalDirVfs`).
    BrowserWasm,
}

impl BoxPlatformProfile {
    /// Returns the default sandboxed [`BoxPlatformProfile`] for the current compile-time target OS/arch.
    #[must_use]
    pub const fn default_sandbox_for_target() -> Self {
        if cfg!(target_os = "ios") {
            Self::IosAppStore
        } else if cfg!(target_arch = "wasm32") {
            Self::BrowserWasm
        } else {
            Self::DesktopSandbox
        }
    }
}

const fn default_ios_extended_applets() -> bool {
    cfg!(feature = "ios-extended-applets")
}

fn default_shell_name() -> String {
    "flm-box".to_owned()
}

/// Execution environment (`cwd`, environment variables, `stdin`, budgets, and sandbox mode).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoxEnv {
    /// Current working directory in canonical VFS coordinates.
    pub cwd: String,
    /// Display name used for interactive shell prompts and process table listings.
    #[serde(default = "default_shell_name")]
    pub shell_name: String,
    /// Environment variables (`PATH`, `HOME`, `USER`, custom script variables).
    pub vars: BTreeMap<String, String>,
    /// Standard input buffer fed into the first stage of a command or pipeline.
    pub stdin: String,
    /// Exit status of the most recently executed applet.
    pub last_exit_code: i32,
    /// Maximum output bytes before middle-elision (`<N bytes omitted>`) is applied.
    pub max_output_bytes: usize,
    /// Max files visited in a recursive walk.
    pub max_walk_files: usize,
    /// Max duration (ms) for a recursive walk.
    pub max_walk_duration_ms: u64,
    /// Whether this execution environment is sandboxed (`true` in Apps/Agents, `false` in CLI `UnsandboxedHost` mode).
    #[serde(default = "default_sandboxed_true")]
    pub sandboxed: bool,
    /// Active platform security profile (`HostUnrestricted`, `DesktopSandbox`, `IosAppStore`, `BrowserWasm`).
    #[serde(default = "BoxPlatformProfile::default_sandbox_for_target")]
    pub platform_profile: BoxPlatformProfile,
    /// Whether extended process/network/symlink applets (`IOS_RESTRICTED_APPLETS`) are unlocked on iOS.
    #[serde(default = "default_ios_extended_applets")]
    pub ios_extended_applets: bool,
    /// Optional external command handler.
    #[serde(skip)]
    pub external_handler: Option<std::sync::Arc<dyn BoxCommandHandler>>,
    /// Interactive shell job table.
    #[serde(default)]
    pub jobs: crate::jobs::ShellJobTable,
    /// Current shell function/script recursion depth (kept outside `vars` so scripts cannot reset it).
    #[serde(skip)]
    pub shell_recursion_depth: usize,
}

impl PartialEq for BoxEnv {
    fn eq(&self, other: &Self) -> bool {
        self.cwd == other.cwd
            && self.vars == other.vars
            && self.stdin == other.stdin
            && self.last_exit_code == other.last_exit_code
            && self.max_output_bytes == other.max_output_bytes
            && self.max_walk_files == other.max_walk_files
            && self.max_walk_duration_ms == other.max_walk_duration_ms
            && self.sandboxed == other.sandboxed
            && self.platform_profile == other.platform_profile
            && self.ios_extended_applets == other.ios_extended_applets
    }
}

impl Eq for BoxEnv {}

impl Default for BoxEnv {
    fn default() -> Self {
        Self::new(DEFAULT_ROOT_PATH)
    }
}

impl BoxEnv {
    /// Creates a new sandboxed `BoxEnv` rooted at `cwd` (default for App / Agent sessions).
    #[must_use]
    pub fn new(cwd: &str) -> Self {
        let canonical_cwd = normalize_vfs_path(DEFAULT_ROOT_PATH, cwd).unwrap_or_else(|err| {
            tracing::debug!("flm-box vfs: failed to normalize cwd '{cwd}': {err}");
            DEFAULT_ROOT_PATH.to_owned()
        });
        let mut vars = BTreeMap::new();
        let _h = vars.insert("HOME".to_owned(), canonical_cwd.clone());
        let _p = vars.insert("PWD".to_owned(), canonical_cwd.clone());
        Self {
            cwd: canonical_cwd,
            shell_name: default_shell_name(),
            vars,
            stdin: String::new(),
            last_exit_code: EXIT_CODE_SUCCESS,
            max_output_bytes: DEFAULT_MAX_BOX_OUTPUT_BYTES,
            max_walk_files: DEFAULT_MAX_WALK_FILES,
            max_walk_duration_ms: DEFAULT_MAX_WALK_DURATION_MS,
            sandboxed: true,
            platform_profile: BoxPlatformProfile::default_sandbox_for_target(),
            ios_extended_applets: default_ios_extended_applets(),
            external_handler: None,
            jobs: crate::jobs::ShellJobTable::new(),
            shell_recursion_depth: 0,
        }
    }

    /// Configures whether this `BoxEnv` enforces sandbox restrictions (`true`) or runs in `UnsandboxedHost` mode (`false`).
    #[must_use]
    pub const fn with_sandboxed(mut self, sandboxed: bool) -> Self {
        self.sandboxed = sandboxed;
        if sandboxed {
            if matches!(self.platform_profile, BoxPlatformProfile::HostUnrestricted) {
                self.platform_profile = BoxPlatformProfile::default_sandbox_for_target();
            }
        } else {
            self.platform_profile = BoxPlatformProfile::HostUnrestricted;
            self.max_output_bytes = usize::MAX;
            self.max_walk_files = usize::MAX;
            self.max_walk_duration_ms = u64::MAX;
        }
        self
    }

    /// Overrides the [`BoxPlatformProfile`] (`HostUnrestricted`, `DesktopSandbox`, `IosAppStore`, `BrowserWasm`).
    #[must_use]
    pub const fn with_platform_profile(mut self, profile: BoxPlatformProfile) -> Self {
        self.platform_profile = profile;
        self.sandboxed = !matches!(profile, BoxPlatformProfile::HostUnrestricted);
        self
    }

    /// Unlocks or locks [`IOS_RESTRICTED_APPLETS`] when running under [`BoxPlatformProfile::IosAppStore`].
    #[must_use]
    pub const fn with_ios_extended_applets(mut self, enabled: bool) -> Self {
        self.ios_extended_applets = enabled;
        self
    }

    /// Returns `true` if `applet` is permitted under the active [`BoxPlatformProfile`] and `sandboxed` mode.
    #[must_use]
    pub fn is_applet_enabled(&self, applet: &str) -> bool {
        if self.platform_profile == BoxPlatformProfile::IosAppStore
            && !self.ios_extended_applets
            && IOS_RESTRICTED_APPLETS.contains(&applet)
        {
            return false;
        }
        if self.sandboxed && SANDBOX_DISABLED_APPLETS.contains(&applet) {
            return false;
        }
        true
    }

    /// Injects host/device memory, storage, and CPU telemetry (`FLM_HOST_MEM_TOTAL_KIB`, `FLM_HOST_MEM_AVAIL_KIB`,
    /// `FLM_HOST_DISK_TOTAL_KIB`, `FLM_HOST_DISK_AVAIL_KIB`, `FLM_HOST_CPU_CORES`) so `free`, `df`, `uptime`,
    /// and `nproc` report exact runtime telemetry on iOS, Android, Web (`wasm32`), macOS, Windows, and Linux.
    #[must_use]
    pub fn with_host_telemetry(
        mut self,
        total_mem_kib: u64,
        avail_mem_kib: u64,
        total_disk_kib: u64,
        avail_disk_kib: u64,
        cpu_cores: usize,
    ) -> Self {
        self.set_var("FLM_HOST_MEM_TOTAL_KIB", &total_mem_kib.to_string());
        self.set_var("FLM_HOST_MEM_AVAIL_KIB", &avail_mem_kib.to_string());
        self.set_var("FLM_HOST_DISK_TOTAL_KIB", &total_disk_kib.to_string());
        self.set_var("FLM_HOST_DISK_AVAIL_KIB", &avail_disk_kib.to_string());
        self.set_var("FLM_HOST_CPU_CORES", &cpu_cores.max(1).to_string());
        self.set_var("BOX_HOST_MEM_TOTAL_KIB", &total_mem_kib.to_string());
        self.set_var("BOX_HOST_MEM_AVAIL_KIB", &avail_mem_kib.to_string());
        self.set_var("BOX_HOST_DISK_TOTAL_KIB", &total_disk_kib.to_string());
        self.set_var("BOX_HOST_DISK_AVAIL_KIB", &avail_disk_kib.to_string());
        self.set_var("BOX_HOST_CPU_CORES", &cpu_cores.max(1).to_string());
        self
    }

    /// Configures the display/shell name used in interactive prompts and process listings.
    #[must_use]
    pub fn with_shell_name(mut self, name: impl Into<String>) -> Self {
        let trimmed = name.into();
        if !trimmed.trim().is_empty() {
            trimmed.trim().clone_into(&mut self.shell_name);
        }
        self
    }

    /// Returns a copy of this `BoxEnv` with `stdin` populated.
    #[must_use]
    pub fn with_stdin(mut self, stdin: &str) -> Self {
        stdin.clone_into(&mut self.stdin);
        self
    }

    /// Configures the maximum output byte cap before middle-elision (`<N bytes omitted>`) is applied.
    #[must_use]
    pub const fn with_max_output_bytes(mut self, max_bytes: usize) -> Self {
        self.max_output_bytes = max_bytes;
        self
    }

    /// Configures walk budgets (`max_files`, `max_duration_ms`) for recursive directory operations.
    #[must_use]
    pub fn with_walk_limits(mut self, max_files: usize, max_duration_ms: u64) -> Self {
        self.max_walk_files = max_files;
        self.max_walk_duration_ms = max_duration_ms.min(MAX_WALK_DURATION_CEILING_MS);
        self
    }

    /// Attaches a [`BoxCommandHandler`] (e.g. `monty` Python interpreter and `flm-vcs` `jj` engine).
    #[must_use]
    pub fn with_external_handler(mut self, handler: std::sync::Arc<dyn BoxCommandHandler>) -> Self {
        self.external_handler = Some(handler);
        self
    }
    /// Sets an environment variable in `self.vars`.
    pub fn set_var(&mut self, key: &str, value: &str) {
        let _previous = self.vars.insert(key.to_owned(), value.to_owned());
    }

    /// Looks up an environment variable by `key`.
    #[must_use]
    pub fn get_var(&self, key: &str) -> Option<&str> {
        self.vars.get(key).map(String::as_str)
    }

    /// Resolves `raw_path` relative to `self.cwd` into a canonical VFS path.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError::InvalidPath`] if the path attempts to traverse above `/`.
    pub fn resolve_path(&self, raw_path: &str) -> Result<String, BoxError> {
        normalize_vfs_path(&self.cwd, raw_path)
    }
}

const WIN_VERBATIM_BACKSLASH_PREFIX: &str = r"\\?\";
const WIN_VERBATIM_SLASH_PREFIX: &str = "//?/";
const WIN_VERBATIM_UNC_BACKSLASH: &str = r"UNC\";
const WIN_VERBATIM_UNC_SLASH: &str = "UNC/";
const WIN_VERBATIM_UNC_TAG_LEN: usize = 4;
const WIN_VERBATIM_LEADING_KEEP_IDX: usize = 3;
const CANONICAL_UNC_SEGMENT: &str = "UNC";

fn has_windows_verbatim_unc_prefix(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix(WIN_VERBATIM_BACKSLASH_PREFIX)
        .or_else(|| trimmed.strip_prefix(WIN_VERBATIM_SLASH_PREFIX))
        .and_then(|rest| {
            let tag = rest.get(..WIN_VERBATIM_UNC_TAG_LEN)?;
            let tail = rest.get(WIN_VERBATIM_UNC_TAG_LEN..)?;
            Some(
                (tag.eq_ignore_ascii_case(WIN_VERBATIM_UNC_BACKSLASH)
                    || tag.eq_ignore_ascii_case(WIN_VERBATIM_UNC_SLASH))
                    && !tail.trim_start_matches(['/', '\\']).is_empty(),
            )
        })
        .unwrap_or(false)
}

/// Strips leading Windows verbatim drive and UNC prefixes from `raw`.
///
/// Rewrites `\\?\C:\...` -> `C:\...` and `\\?\UNC\<server>\<share>\...` -> `\UNC\<server>\<share>\...`.
#[must_use]
pub fn strip_windows_verbatim_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed
        .strip_prefix(WIN_VERBATIM_BACKSLASH_PREFIX)
        .or_else(|| trimmed.strip_prefix(WIN_VERBATIM_SLASH_PREFIX))
    {
        if is_windows_drive_prefix(rest) {
            return rest.trim_start_matches(['/', '\\']);
        }
        if has_windows_verbatim_unc_prefix(trimmed)
            && let Some(with_leading_sep) = trimmed.get(WIN_VERBATIM_LEADING_KEEP_IDX..)
        {
            return with_leading_sep;
        }
    }
    trimmed
}

/// Returns `true` if `s` starts with an ASCII drive letter and colon (`C:`, `C:/...`, `C:\...`, `/C:`, `/C:/...`).
#[must_use]
pub fn is_windows_drive_prefix(s: &str) -> bool {
    let trimmed = s.trim_start_matches(['/', '\\']);
    match trimmed.as_bytes() {
        [first, b':'] | [first, b':', b'/' | b'\\', ..] => first.is_ascii_alphabetic(),
        _ => false,
    }
}

const fn is_windows_drive_segment(segment: &str) -> bool {
    matches!(segment.as_bytes(), [first, b':'] if first.is_ascii_alphabetic())
}

/// Normalizes `raw_path` against `base_cwd` into a canonical `/`-prefixed POSIX path.
///
/// Supports Windows drive letters (`C:\...`, `C:/...`, `/C:/...`), Windows extended-length
/// verbatim drive and UNC prefixes (`\\?\C:\...`, `\\?\UNC\<server>\<share>\...`), and
/// backslash path separators (`\`).
///
/// # Errors
///
/// Returns [`BoxError::InvalidPath`] if `raw_path` is empty or traverses above the root directory.
pub fn normalize_vfs_path(base_cwd: &str, raw_path: &str) -> Result<String, BoxError> {
    let raw_is_verbatim_unc = has_windows_verbatim_unc_prefix(raw_path);
    let trimmed = strip_windows_verbatim_prefix(raw_path);
    if trimmed.is_empty() {
        return Err(BoxError::InvalidPath {
            path: raw_path.to_owned(),
            reason: "path must not be empty".to_owned(),
        });
    }

    let base_is_verbatim_unc = has_windows_verbatim_unc_prefix(base_cwd);
    let clean_base = strip_windows_verbatim_prefix(base_cwd);
    let is_abs = trimmed.starts_with(PATH_SEP_CHAR)
        || trimmed.starts_with('\\')
        || is_windows_drive_prefix(trimmed);

    let mut stack: Vec<String> = Vec::new();
    if !is_abs {
        for part in clean_base.split(['/', '\\']) {
            if !part.is_empty() && part != CURRENT_DIR_COMPONENT {
                if stack.is_empty() && is_windows_drive_segment(part) {
                    stack.push(part.to_ascii_uppercase());
                } else if stack.is_empty()
                    && base_is_verbatim_unc
                    && part.eq_ignore_ascii_case(CANONICAL_UNC_SEGMENT)
                {
                    stack.push(CANONICAL_UNC_SEGMENT.to_owned());
                } else {
                    stack.push(part.to_owned());
                }
            }
        }
    }

    for part in trimmed.split(['/', '\\']) {
        if part.is_empty() || part == CURRENT_DIR_COMPONENT {
            continue;
        }
        if part == PARENT_DIR_COMPONENT {
            if stack.pop().is_none() {
                return Err(BoxError::InvalidPath {
                    path: raw_path.to_owned(),
                    reason: "path traversal escapes root '/'".to_owned(),
                });
            }
        } else if stack.is_empty() && is_windows_drive_segment(part) {
            stack.push(part.to_ascii_uppercase());
        } else if stack.is_empty()
            && raw_is_verbatim_unc
            && part.eq_ignore_ascii_case(CANONICAL_UNC_SEGMENT)
        {
            stack.push(CANONICAL_UNC_SEGMENT.to_owned());
        } else {
            stack.push(part.to_owned());
        }
    }

    if stack.is_empty() {
        return Ok(ROOT_SLASH.to_owned());
    }

    let mut out = String::new();
    for segment in stack {
        out.push(PATH_SEP_CHAR);
        out.push_str(&segment);
    }
    Ok(out)
}

/// Shared file byte buffer and optional precomputed SHA-256 hex digest returned by [`BoxVfs::snapshot_entries`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VfsSnapshotEntry {
    /// Immutable reference-counted file bytes (`O(1)` clone across unchanged snapshots).
    pub bytes: std::sync::Arc<[u8]>,
    /// Precomputed 64-character lowercase SHA-256 hex digest when cached by the VFS backend.
    pub cached_sha256: Option<String>,
}

/// Cross-platform virtual filesystem trait abstracting Desktop (`OsBoxVfs`),
/// Browser Web Worker OPFS (`BrowserLocalDirVfs`), and iOS containers (`IosSecurityScopedVfs`).
pub trait BoxVfs: Send + Sync + fmt::Debug {
    /// Returns the canonical root directory path for this VFS instance.
    fn root_path(&self) -> &str;

    /// Reads the raw bytes of a file at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if the file does not exist, is a directory, or violates sandbox rules.
    fn read_file(&self, path: &str) -> Result<Vec<u8>, BoxError>;

    /// Reads a UTF-8 string from a file at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if reading fails or if the bytes are not valid UTF-8.
    fn read_to_string(&self, path: &str) -> Result<String, BoxError> {
        let bytes = self.read_file(path)?;
        String::from_utf8(bytes).map_err(|err| BoxError::IoError {
            path: path.to_owned(),
            detail: format!("invalid UTF-8 content: {err}"),
        })
    }

    /// Writes `contents` to `path`, creating parent directories if needed.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if `path` is a directory or outside allowed boundaries.
    fn write_file(&self, path: &str, contents: &[u8]) -> Result<(), BoxError>;

    /// Appends `contents` to `path`, creating the file if it does not exist.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if `path` is a directory or cannot be written.
    fn append_file(&self, path: &str, contents: &[u8]) -> Result<(), BoxError> {
        let mut current = if self.exists(path) {
            self.read_file(path)?
        } else {
            Vec::new()
        };
        current.extend_from_slice(contents);
        self.write_file(path, &current)
    }

    /// Removes a regular file at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if `path` does not exist or is a directory.
    fn remove_file(&self, path: &str) -> Result<(), BoxError>;

    /// Recursively removes a directory and all its descendants.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if `path` does not exist.
    fn remove_dir_all(&self, path: &str) -> Result<(), BoxError>;

    /// Creates a directory and all missing parent directories.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if a parent component is a regular file.
    fn create_dir_all(&self, path: &str) -> Result<(), BoxError>;

    /// Lists immediate child entries inside directory `path`, sorted lexicographically by name.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if `path` does not exist or is not a directory.
    fn list_dir(&self, path: &str) -> Result<Vec<VfsDirEntry>, BoxError>;

    /// Queries metadata (`kind`, `size_bytes`, `modified_unix_ms`) for `path`.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError::PathNotFound`] if `path` does not exist.
    fn metadata(&self, path: &str) -> Result<VfsMetadata, BoxError>;

    /// Returns `true` if a file or directory exists at `path`.
    fn exists(&self, path: &str) -> bool;

    /// Returns `true` if `path` exists and is a directory (`VfsNodeKind::Directory`).
    fn is_dir(&self, path: &str) -> bool {
        self.metadata(path)
            .is_ok_and(|meta| meta.kind == VfsNodeKind::Directory)
    }

    /// Alias for [`BoxVfs::list_dir`].
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if `path` does not exist or is not a directory.
    fn read_dir(&self, path: &str) -> Result<Vec<VfsDirEntry>, BoxError> {
        self.list_dir(path)
    }

    /// Alias for [`BoxVfs::create_dir_all`].
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if directory creation fails.
    fn mkdir_p(&self, path: &str) -> Result<(), BoxError> {
        self.create_dir_all(path)
    }

    /// Copies a file from `src` to `dst`, returning the number of bytes copied.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if `src` cannot be read or `dst` cannot be written.
    fn copy_file(&self, src: &str, dst: &str) -> Result<u64, BoxError> {
        let data = self.read_file(src)?;
        let len = data.len() as u64;
        self.write_file(dst, &data)?;
        Ok(len)
    }

    /// Renames or moves a file or directory tree from `src` to `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if `src` does not exist or `dst` cannot be written.
    fn rename_path(&self, src: &str, dst: &str) -> Result<(), BoxError>;

    /// Creates an empty file at `path` if missing, and updates its modification timestamp.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if `path` is a directory or cannot be written.
    fn touch_file(&self, path: &str, timestamp_ms: u64) -> Result<(), BoxError>;

    /// Performs a virtual or sandboxed HTTP `GET` request for `wget` and `curl` applets.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError::HttpError`] if the URL is unreachable or not registered.
    fn http_get(&self, url: &str) -> Result<Vec<u8>, BoxError>;

    /// Captures a complete map of all regular files (`canonical_path -> bytes`) under `root_path`.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if the directory tree cannot be traversed.
    fn snapshot_files(&self) -> Result<BTreeMap<String, Vec<u8>>, BoxError>;

    /// Captures workspace files along with reference-counted byte buffers and optional cached
    /// SHA-256 digests (`canonical_path -> VfsSnapshotEntry`).
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if the directory tree cannot be traversed.
    fn snapshot_entries(&self) -> Result<BTreeMap<String, VfsSnapshotEntry>, BoxError> {
        let files = self.snapshot_files()?;
        Ok(files
            .into_iter()
            .map(|(path, bytes)| {
                (
                    path,
                    VfsSnapshotEntry {
                        bytes: std::sync::Arc::from(bytes),
                        cached_sha256: None,
                    },
                )
            })
            .collect())
    }

    /// Returns `true` if `path` is a symbolic link on the underlying filesystem (`false` by default).
    ///
    /// Used by recursive walkers (`rg`, `grep -r`, `find`, `fd`, `tree`, `du`) to avoid traversing
    /// directory symlinks (e.g. symlinked subrepos or monorepo mounts) unless `-L`/`--follow` is set.
    fn is_symlink(&self, _path: &str) -> bool {
        false
    }

    /// Returns the underlying host filesystem root directory if this VFS is backed by a host OS directory (`OsBoxVfs`).
    #[cfg(not(target_arch = "wasm32"))]
    fn host_root(&self) -> Option<&std::path::Path> {
        None
    }

    /// Registers a virtual HTTP route payload for loopback `wget` / `curl` requests inside the sandbox.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if the underlying route table lock is poisoned.
    fn register_http_route(&self, _url: &str, _payload: Vec<u8>) -> Result<(), BoxError> {
        Ok(())
    }
}

mod vfs_overlay;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use vfs_overlay::perform_tcp_http_get;
pub use vfs_overlay::{
    BranchOverlayVfs, InMemoryBoxVfs, JJ_SCRATCH_BRANCHES_VFS_SUBPATH, JJ_SCRATCH_WORK_SUBDIR,
};

#[cfg(test)]
mod verbatim_unc_tests {
    use super::{normalize_vfs_path, strip_windows_verbatim_prefix};

    #[test]
    fn test_strip_windows_verbatim_prefix_handles_drive_and_unc() {
        assert_eq!(
            strip_windows_verbatim_prefix(r"\\?\C:\Projects\flm"),
            r"C:\Projects\flm"
        );
        assert_eq!(
            strip_windows_verbatim_prefix("//?/D:/Projects/flm"),
            "D:/Projects/flm"
        );
        assert_eq!(
            strip_windows_verbatim_prefix(r"\\?\UNC\wsl.localhost\Ubuntu\root\repo"),
            r"\UNC\wsl.localhost\Ubuntu\root\repo"
        );
        assert_eq!(
            strip_windows_verbatim_prefix("//?/UNC/fileserver/teamshare/repo"),
            "/UNC/fileserver/teamshare/repo"
        );
        assert_eq!(
            normalize_vfs_path("/workspace", r"\\?\UNC\wsl.localhost\Ubuntu\root\repo")
                .expect("normalize UNC"),
            "/UNC/wsl.localhost/Ubuntu/root/repo"
        );
    }
}
