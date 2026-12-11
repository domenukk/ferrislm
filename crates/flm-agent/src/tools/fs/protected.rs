//! Single source of truth for agent-protected configuration and secret files (`L164.A.3`).
//!
//! Every classifier, shell guard, and tamper snapshot in the agent derives from
//! [`PROTECTED_FILES`], so adding a protected name here protects it everywhere at once:
//! - [`ProtectedFileClass::Config`] files are readable but never writable by agent tools.
//! - [`ProtectedFileClass::Secret`] files are neither readable nor writable by agent tools.

use std::{
    fs, io,
    path::{Component, Path, PathBuf},
};

use crate::{permission::Permission, tool::ToolError, types::ToolName};

/// Error message returned when direct file writes or edits targeting `.ferrislm/*` or `agent.toml` / `mcp.json` are attempted.
pub const ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED: &str = "Direct file writes to .ferrislm/* or agent.toml/mcp.json are prohibited. Use the config_set tool instead.";

/// Error message returned when an agent tool attempts to read or write a secret file.
pub const ERR_MSG_SECRET_FILE_ACCESS_PROHIBITED: &str =
    "Agent access to secret files (agent.local.toml, secrets.toml) is prohibited.";

/// Error message prefix returned when rolling back a tampered protected file failed.
pub const ERR_MSG_PROTECTED_CONFIG_RESTORE_FAILED: &str =
    "Protected configuration was tampered with and could not be fully restored";

/// Access class of an agent-protected file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtectedFileClass {
    /// Agent configuration: readable, never writable by agent tools.
    Config,
    /// Secret material (API keys, tokens): never readable nor writable by agent tools.
    Secret,
}

/// One protected filename and its access class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProtectedFile {
    /// Lowercase file name matched case-insensitively.
    pub name: &'static str,
    /// Access class enforced for this file.
    pub class: ProtectedFileClass,
}

/// SSOT list of protected file names (matched case-insensitively against the final path component).
pub const PROTECTED_FILES: &[ProtectedFile] = &[
    ProtectedFile {
        name: "agent.toml",
        class: ProtectedFileClass::Config,
    },
    ProtectedFile {
        name: "config.toml",
        class: ProtectedFileClass::Config,
    },
    ProtectedFile {
        name: "flm.toml",
        class: ProtectedFileClass::Config,
    },
    ProtectedFile {
        name: "mcp.json",
        class: ProtectedFileClass::Config,
    },
    ProtectedFile {
        name: "opencode.json",
        class: ProtectedFileClass::Config,
    },
    ProtectedFile {
        name: ".agent.toml",
        class: ProtectedFileClass::Config,
    },
    ProtectedFile {
        name: ".mcp.json",
        class: ProtectedFileClass::Config,
    },
    ProtectedFile {
        name: "agent.local.toml",
        class: ProtectedFileClass::Secret,
    },
    ProtectedFile {
        name: "secrets.toml",
        class: ProtectedFileClass::Secret,
    },
];

/// Lowercase prefixes of transient backup/atomic-write files that belong to protected configs.
const PROTECTED_TEMP_FILE_PREFIXES: &[&str] = &[
    "agent.toml.bak",
    "agent.toml.tmp",
    ".agent.toml.tmp",
    ".flm_tmp_agent.toml",
    ".flm_tmp_config.toml",
    ".flm_tmp_mcp.json",
];

/// Project-local configuration directory; every file beneath it is protected.
pub const FERRISLM_CONFIG_DIR: &str = ".ferrislm";
/// Short project-local configuration directory; every file beneath it is protected.
pub const FLM_CONFIG_DIR: &str = ".flm";
const PROTECTED_WORKSPACE_DIRS_LOWER: &[&str] = &[".flm", ".ferrislm", ".claude", ".opencode"];
/// Per-user XDG configuration directory name beneath the user home directory.
const XDG_CONFIG_DIR: &str = ".config";
/// Application directory names beneath the XDG configuration directory.
const XDG_APP_DIR_NAMES: &[&str] = &["ferrislm", "flm"];
/// XDG configuration and VCS hook path fragments checked by path and shell mutation heuristics.
const XDG_CONFIG_APP_FRAGMENTS: &[&str] = &[
    ".config/ferrislm",
    ".config/flm",
    ".config/edge0",
    ".git/hooks",
];
/// Environment variable naming the XDG configuration home.
const ENV_XDG_CONFIG_HOME: &str = "XDG_CONFIG_HOME";
/// Environment variable naming the user's home directory.
const ENV_HOME: &str = "HOME";
/// Environment variable naming the Windows user profile directory.
const ENV_USERPROFILE: &str = "USERPROFILE";
/// Environment variable naming the Windows roaming application data directory.
const ENV_APPDATA: &str = "APPDATA";
/// Environment variable naming the Windows local application data directory.
const ENV_LOCALAPPDATA: &str = "LOCALAPPDATA";

/// Shell redirection / file-mutating fragments rejected next to a protected config mention.
const SHELL_DIRECT_MUTATION_FRAGMENTS: &[&str] =
    &[">", "tee ", "rm ", "mv ", "cp ", "sed ", "truncate "];
/// Shell words that can mutate a file when the command mentions a protected config.
const SHELL_MUTATOR_WORDS: &[&str] = &[
    "tee", "sed", "mv", "cp", "rm", "unlink", "dd", "truncate", "python", "python3", "perl",
    "ruby", "node", "awk", "ln", "chmod",
];
/// Shell redirection operator.
const SHELL_REDIRECT: char = '>';

/// Returns the [`ProtectedFileClass`] of a bare file name, if it is protected.
#[must_use]
pub fn protected_file_class(name: &str) -> Option<ProtectedFileClass> {
    let lower = name.to_ascii_lowercase();
    if let Some(entry) = PROTECTED_FILES.iter().find(|entry| entry.name == lower) {
        return Some(entry.class);
    }
    PROTECTED_TEMP_FILE_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
        .then_some(ProtectedFileClass::Config)
}

fn is_protected_config_filename(name: &str) -> bool {
    protected_file_class(name).is_some()
}

/// Returns `true` if the final component of `path` names a [`ProtectedFileClass::Secret`] file.
#[must_use]
pub fn is_secret_file_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(protected_file_class)
        == Some(ProtectedFileClass::Secret)
}

/// Builds the typed denial returned when an agent tool touches a secret file.
#[must_use]
pub fn secret_file_access_denied(tool_name: &ToolName, permission: Permission) -> ToolError {
    ToolError::PermissionDenied {
        name: tool_name.clone(),
        permission,
        reason: ERR_MSG_SECRET_FILE_ACCESS_PROHIBITED.to_owned(),
    }
}

fn is_xdg_app_dir_pair(parent: &str, child: &str) -> bool {
    let joined = format!(
        "{}/{}",
        parent.to_ascii_lowercase(),
        child.to_ascii_lowercase()
    );
    XDG_CONFIG_APP_FRAGMENTS.contains(&joined.as_str())
}

/// Returns true if `raw_path` targets `.flm/*`, `.ferrislm/*`, `.claude/*`, `.opencode/*`,
/// `.git/hooks/*`, `.config/flm/*`, `.config/ferrislm/*`, or a protected configuration file.
#[must_use]
pub fn is_ferrislm_path(raw_path: &str) -> bool {
    if flm_config::is_plan_artifact_path(raw_path) {
        return false;
    }
    let unified = raw_path.replace('\\', "/");
    let mut normalized: Vec<String> = Vec::new();
    for component in Path::new(&unified).components() {
        match component {
            Component::Normal(part) => {
                if let Some(part_str) = part.to_str() {
                    let lower = part_str.to_ascii_lowercase();
                    if PROTECTED_WORKSPACE_DIRS_LOWER.contains(&lower.as_str()) {
                        return true;
                    }
                    normalized.push(lower);
                }
            }
            Component::ParentDir => {
                if normalized.pop().is_none() {
                    tracing::trace!(raw_path, "leading '..' in protected-path classification");
                }
            }
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    if let Some(last) = normalized.last()
        && is_protected_config_filename(last)
    {
        return true;
    }
    normalized
        .windows(2)
        .any(|window| matches!(window, [parent, child] if is_xdg_app_dir_pair(parent, child)))
}

/// Verifies whether a resolved filesystem path inside or outside `sandbox_root` targets a protected config file or directory.
#[must_use]
pub fn is_protected_config_resolved_path(resolved_path: &Path, sandbox_root: &Path) -> bool {
    match resolved_path.strip_prefix(sandbox_root) {
        Ok(rel) => {
            if let Some(rel_str) = rel.to_str() {
                if flm_config::is_plan_artifact_path_in_workspace(sandbox_root, rel_str) {
                    return false;
                }
                if is_ferrislm_path(rel_str) {
                    return true;
                }
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, path = %resolved_path.display(), "Path is outside sandbox_root in is_protected_config_resolved_path");
        }
    }
    if is_ferrislm_path(&resolved_path.to_string_lossy()) {
        return true;
    }
    resolved_path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(is_protected_config_filename)
}

/// Returns `true` if lowercase `command` mentions any protected file, `.flm`/`.ferrislm`/`.claude`/`.opencode`/`.git/hooks`, or an XDG app dir.
fn mentions_protected_target(lower: &str) -> bool {
    PROTECTED_FILES
        .iter()
        .any(|entry| lower.contains(entry.name))
        || PROTECTED_WORKSPACE_DIRS_LOWER
            .iter()
            .any(|dir| lower.contains(dir))
        || XDG_CONFIG_APP_FRAGMENTS
            .iter()
            .any(|fragment| lower.contains(fragment))
}

/// Returns `true` if lowercase `command` mentions any [`ProtectedFileClass::Secret`] file.
fn mentions_secret_file(lower: &str) -> bool {
    PROTECTED_FILES
        .iter()
        .filter(|entry| entry.class == ProtectedFileClass::Secret)
        .any(|entry| lower.contains(entry.name))
}

/// Returns `true` if a restricted shell command attempts to mutate a protected configuration file.
///
/// Detects writes, redirects, overwrites, or deletions targeting any name in [`PROTECTED_FILES`],
/// `.ferrislm/*`, or `.config/ferrislm/*` when `full_shell = false`.
#[must_use]
pub fn is_protected_config_shell_mutation(command: &str) -> bool {
    let lower = command.to_ascii_lowercase();
    if !mentions_protected_target(&lower) {
        return false;
    }
    if lower.contains(SHELL_REDIRECT) {
        return true;
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .filter(|s| !s.is_empty())
        .any(|word| SHELL_MUTATOR_WORDS.contains(&word))
}

/// Byte state of one protected file at snapshot or verification time.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ProtectedFileState {
    /// No filesystem entry exists at the path.
    Absent,
    /// A readable file with these exact bytes exists.
    Present(Vec<u8>),
    /// An entry exists but cannot be read as a file (directory, permission error, ...).
    Unreadable(io::ErrorKind),
}

impl ProtectedFileState {
    fn read(path: &Path) -> Self {
        match fs::read(path) {
            Ok(bytes) => Self::Present(bytes),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Self::Absent,
            Err(err) => {
                tracing::warn!(error = %err, path = %path.display(), "protected config entry exists but is unreadable");
                Self::Unreadable(err.kind())
            }
        }
    }
}

/// Filesystem operation that failed while rolling back a tampered protected file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RestoreOp {
    CreateParent,
    RemoveReplacement,
    WriteOriginal,
    RemoveCreated,
    /// The pre-execution state was unreadable, so the original bytes are unknown.
    OriginalUnknown,
}

impl RestoreOp {
    const fn as_str(self) -> &'static str {
        match self {
            Self::CreateParent => "create parent directory",
            Self::RemoveReplacement => "remove replaced entry",
            Self::WriteOriginal => "write original bytes",
            Self::RemoveCreated => "remove newly created file",
            Self::OriginalUnknown => "restore unreadable original",
        }
    }
}

/// One failed rollback step, reported as a typed error instead of being discarded.
#[derive(Debug)]
struct RestoreFailure {
    path: PathBuf,
    op: RestoreOp,
    detail: String,
}

impl RestoreFailure {
    fn io(path: &Path, op: RestoreOp, err: &io::Error) -> Self {
        Self {
            path: path.to_path_buf(),
            op,
            detail: err.to_string(),
        }
    }
}

/// Captures pre-execution byte snapshots of protected configuration and secret files.
///
/// Any obfuscated write or deletion from a non-`full_shell` subprocess (e.g. on Android/iOS or
/// sandboxed desktop shell) is atomically rolled back and rejected with `PermissionDenied`;
/// a rollback that itself fails surfaces as [`ToolError::ExecutionFailed`].
#[derive(Debug, Clone)]
pub struct ProtectedConfigSnapshot {
    entries: Vec<(PathBuf, ProtectedFileState)>,
}

impl ProtectedConfigSnapshot {
    /// Captures the current byte contents (or absence) of every [`PROTECTED_FILES`] entry in `cwd`,
    /// `workspace_root`, their `.ferrislm/` directories, and the user's XDG config directories.
    #[must_use]
    pub fn capture(cwd: Option<&Path>, workspace_root: Option<&Path>) -> Self {
        let mut dirs: Vec<PathBuf> = Vec::new();
        for dir in [cwd, workspace_root].into_iter().flatten() {
            if !dirs.iter().any(|known| known == dir) {
                dirs.push(dir.to_path_buf());
                dirs.push(dir.join(FERRISLM_CONFIG_DIR));
                dirs.push(dir.join(FLM_CONFIG_DIR));
            }
        }
        dirs.extend(Self::user_config_dirs());
        let mut entries = Vec::with_capacity(dirs.len() * PROTECTED_FILES.len());
        for dir in &dirs {
            for entry in PROTECTED_FILES {
                let path = dir.join(entry.name);
                let state = ProtectedFileState::read(&path);
                entries.push((path, state));
            }
        }
        Self { entries }
    }

    fn user_config_dirs() -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        match std::env::var(ENV_XDG_CONFIG_HOME) {
            Ok(xdg) if !xdg.trim().is_empty() => {
                let base = PathBuf::from(xdg);
                dirs.extend(XDG_APP_DIR_NAMES.iter().map(|app| base.join(app)));
            }
            Ok(_) => tracing::trace!("{ENV_XDG_CONFIG_HOME} is empty"),
            Err(err) => tracing::trace!(error = %err, "{ENV_XDG_CONFIG_HOME} not set"),
        }
        match std::env::var(ENV_HOME) {
            Ok(home) if !home.trim().is_empty() => {
                let base = PathBuf::from(home).join(XDG_CONFIG_DIR);
                dirs.extend(XDG_APP_DIR_NAMES.iter().map(|app| base.join(app)));
            }
            Ok(_) => tracing::trace!("{ENV_HOME} is empty"),
            Err(err) => tracing::trace!(error = %err, "{ENV_HOME} not set"),
        }
        match std::env::var(ENV_USERPROFILE) {
            Ok(profile) if !profile.trim().is_empty() => {
                let base = PathBuf::from(profile).join(XDG_CONFIG_DIR);
                dirs.extend(XDG_APP_DIR_NAMES.iter().map(|app| base.join(app)));
            }
            Ok(_) => tracing::trace!("{ENV_USERPROFILE} is empty"),
            Err(err) => tracing::trace!(error = %err, "{ENV_USERPROFILE} not set"),
        }
        for win_dir_var in [ENV_LOCALAPPDATA, ENV_APPDATA] {
            match std::env::var(win_dir_var) {
                Ok(dir) if !dir.trim().is_empty() => {
                    let base = PathBuf::from(dir);
                    dirs.extend(XDG_APP_DIR_NAMES.iter().map(|app| base.join(app)));
                }
                Ok(_) => tracing::trace!("{win_dir_var} is empty"),
                Err(err) => tracing::trace!(error = %err, "{win_dir_var} not set"),
            }
        }
        dirs
    }

    /// Rejects restricted-shell commands that directly mention secret files, or that redirect
    /// or write to protected config files.
    ///
    /// # Errors
    /// Returns [`ToolError::PermissionDenied`] with [`Permission::ReadLocal`] for any secret-file
    /// mention, or [`Permission::WriteLocal`] for a direct protected-config mutation.
    pub fn check_direct_shell_command(
        tool_name: &ToolName,
        command: &str,
    ) -> Result<(), ToolError> {
        let lower = command.to_ascii_lowercase();
        if mentions_secret_file(&lower) {
            return Err(secret_file_access_denied(tool_name, Permission::ReadLocal));
        }
        let writes_or_mutates = SHELL_DIRECT_MUTATION_FRAGMENTS
            .iter()
            .any(|op| lower.contains(op));
        if mentions_protected_target(&lower) && writes_or_mutates {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }
        Ok(())
    }

    /// Verifies protected file integrity and restores any tampered entry to its captured state.
    ///
    /// Every entry is checked and restored even if an earlier restore fails.
    ///
    /// # Errors
    /// Returns [`ToolError::ExecutionFailed`] if any rollback step failed (the failing paths and
    /// operations are listed), or [`ToolError::PermissionDenied`] if tampering was detected and
    /// fully rolled back.
    pub fn verify_and_restore(&self, tool_name: &ToolName) -> Result<(), ToolError> {
        let mut tampered = false;
        let mut failures: Vec<RestoreFailure> = Vec::new();
        for (path, original) in &self.entries {
            let current = ProtectedFileState::read(path);
            if &current == original {
                continue;
            }
            tampered = true;
            tracing::warn!(path = %path.display(), "protected config tampering detected; restoring");
            if let Err(failure) = Self::restore_entry(path, original) {
                tracing::error!(
                    path = %failure.path.display(),
                    op = failure.op.as_str(),
                    detail = %failure.detail,
                    "failed to restore tampered protected config"
                );
                failures.push(failure);
            }
        }
        if !failures.is_empty() {
            let detail = failures
                .iter()
                .map(|f| format!("{} ({}): {}", f.path.display(), f.op.as_str(), f.detail))
                .collect::<Vec<_>>()
                .join("; ");
            return Err(ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!("{ERR_MSG_PROTECTED_CONFIG_RESTORE_FAILED}: {detail}"),
            });
        }
        if tampered {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }
        Ok(())
    }

    fn restore_entry(path: &Path, original: &ProtectedFileState) -> Result<(), RestoreFailure> {
        match original {
            ProtectedFileState::Present(bytes) => {
                Self::remove_non_regular_entry(path)?;
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|err| RestoreFailure::io(parent, RestoreOp::CreateParent, &err))?;
                }
                fs::write(path, bytes)
                    .map_err(|err| RestoreFailure::io(path, RestoreOp::WriteOriginal, &err))
            }
            ProtectedFileState::Absent => fs::remove_file(path)
                .map_err(|err| RestoreFailure::io(path, RestoreOp::RemoveCreated, &err)),
            ProtectedFileState::Unreadable(kind) => Err(RestoreFailure {
                path: path.to_path_buf(),
                op: RestoreOp::OriginalUnknown,
                detail: format!("original entry was unreadable at capture time ({kind})"),
            }),
        }
    }

    /// Removes a symlink or other non-regular entry so restoring never writes through it.
    fn remove_non_regular_entry(path: &Path) -> Result<(), RestoreFailure> {
        match fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_file() => Ok(()),
            Ok(_non_regular) => fs::remove_file(path)
                .map_err(|err| RestoreFailure::io(path, RestoreOp::RemoveReplacement, &err)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(RestoreFailure::io(path, RestoreOp::RemoveReplacement, &err)),
        }
    }
}
