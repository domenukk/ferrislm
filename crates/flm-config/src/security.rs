#![forbid(unsafe_code)]
//! Filesystem path normalization, canonicalization, sandbox validation, and SSRF security checks.

use std::{
    path::{Component, Path, PathBuf},
    sync::RwLock,
};

use crate::error::ConfigError;
pub use crate::ssrf::{
    ALIBABA_METADATA_IPV4, CLOUD_METADATA_IPV4, HOST_INSTANCE_DATA, HOST_LOCALHOST, HOST_METADATA,
    HOST_METADATA_GOOGLE, HOST_METADATA_TENCENT, is_rfc1918_ipv4, is_ssrf_blocked_hostname,
    is_ssrf_blocked_ip, is_ssrf_blocked_ip_ext, is_ssrf_blocked_ip_strict,
    is_ssrf_blocked_ip_with_options, is_ssrf_blocked_ipv4, is_ssrf_blocked_ipv6,
    parse_alternative_ipv4, parse_ip_or_numeric_host,
};

static FALLBACK_HOME_DIR: RwLock<Option<PathBuf>> = RwLock::new(None);

const ENV_HOME: &str = "HOME";
const ENV_USERPROFILE: &str = "USERPROFILE";
const ROOT_DIR_STR: &str = "/";
const TILDE_STR: &str = "~";
const TILDE_SLASH_PREFIX: &str = "~/";
const TILDE_BACKSLASH_PREFIX: &str = r"~\";
const CURRENT_DIR_SEGMENT: &str = ".";
const RECURSIVE_GLOB_SLASH_SUFFIX: &str = "/**";
const RECURSIVE_GLOB_BACKSLASH_SUFFIX: &str = r"\**";
#[cfg(not(target_arch = "wasm32"))]
const FALLBACK_TMP_SUBDIR: &str = "tmp";
const UNRESOLVED_HOME_SENTINEL: &str = "/var/empty/flm-unresolved-home";

/// Sets a fallback home directory used by [`expand_tilde`] when the `HOME` environment variable is unset or `/` (e.g. on Android/iOS).
pub fn set_fallback_home_dir(path: PathBuf) {
    match FALLBACK_HOME_DIR.write() {
        Ok(mut guard) => {
            *guard = Some(path);
        }
        Err(err) => {
            tracing::warn!("Failed to acquire write lock on FALLBACK_HOME_DIR: {err}");
        }
    }
}

fn read_fallback_home_dir() -> Option<PathBuf> {
    match FALLBACK_HOME_DIR.read() {
        Ok(guard) => guard.clone(),
        Err(err) => {
            tracing::warn!("Failed to acquire read lock on FALLBACK_HOME_DIR: {err}");
            None
        }
    }
}

/// Resolves the effective user home directory if configured via `HOME`, `USERPROFILE`, or [`set_fallback_home_dir`].
#[must_use]
pub fn try_resolve_home_dir() -> Option<PathBuf> {
    let fallback_opt = read_fallback_home_dir();
    for var in [ENV_HOME, ENV_USERPROFILE] {
        match std::env::var(var) {
            Ok(home) => {
                let trimmed = home.trim();
                if !trimmed.is_empty() {
                    if trimmed == ROOT_DIR_STR
                        && let Some(fallback) = &fallback_opt
                    {
                        return Some(fallback.clone());
                    }
                    return Some(PathBuf::from(trimmed));
                }
                tracing::trace!("{var} environment variable is empty; checking next");
            }
            Err(err) => tracing::trace!("{var} not set for tilde expansion ({err}); checking next"),
        }
    }
    fallback_opt
}

/// Resolves the effective user home directory, honoring [`set_fallback_home_dir`] when `HOME` is
/// unset or set to the read-only root directory `/` (Android Zygote default).
///
/// Never falls back to world-writable `/tmp`; returns a non-writable sentinel path with a warning
/// if no home directory can be resolved.
#[must_use]
pub fn resolve_home_dir() -> PathBuf {
    if let Some(home) = try_resolve_home_dir() {
        return home;
    }
    tracing::warn!(
        sentinel = UNRESOLVED_HOME_SENTINEL,
        "No HOME, USERPROFILE, or fallback home directory set; refusing world-writable temp_dir fallback"
    );
    PathBuf::from(UNRESOLVED_HOME_SENTINEL)
}

#[cfg(target_arch = "wasm32")]
const WASM_VIRTUAL_TMP_DIR: &str = "/tmp";

/// Resolves a writable temporary directory.
///
/// Falls back to `<fallback_home>/tmp` when [`set_fallback_home_dir`] is configured
/// on sandboxed mobile targets where `/tmp` or `/data/local/tmp` is inaccessible.
#[must_use]
pub fn resolve_writable_temp_dir() -> PathBuf {
    #[cfg(target_arch = "wasm32")]
    {
        PathBuf::from(WASM_VIRTUAL_TMP_DIR)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let sys_tmp = std::env::temp_dir();
        let home_is_root = match std::env::var(ENV_HOME) {
            Ok(val) => val.trim() == ROOT_DIR_STR,
            Err(err) => {
                tracing::trace!("{ENV_HOME} not set ({err})");
                false
            }
        };
        if !home_is_root && sys_tmp.is_dir() {
            return sys_tmp;
        }
        if let Some(fallback) = read_fallback_home_dir() {
            let app_tmp = fallback.join(FALLBACK_TMP_SUBDIR);
            if let Err(err) = std::fs::create_dir_all(&app_tmp) {
                tracing::debug!(error = %err, path = %app_tmp.display(), "Failed to create fallback tmp dir");
            }
            return app_tmp;
        }
        sys_tmp
    }
}

const VERBATIM_PREFIX: &str = r"\\?\";
const VERBATIM_SLASH_PREFIX: &str = "//?/";
const VERBATIM_UNC_BACKSLASH: &str = r"UNC\";
const VERBATIM_UNC_SLASH: &str = "UNC/";
const VERBATIM_UNC_PREFIX_LEN: usize = 4;
const UNC_BACKSLASH_ROOT: &str = r"\\";
const UNC_SLASH_ROOT: &str = "//";
const CYGDRIVE_PREFIX: &str = "/cygdrive/";
const WINDOWS_DRIVE_SEPARATOR: char = ':';
const POSIX_PATH_SEP: char = '/';
const WINDOWS_PATH_SEP: char = '\\';

/// Strips Windows extended-length verbatim drive and UNC prefixes from `s` (`L177.A.2`).
///
/// Rewrites `\\?\C:\...` -> `C:\...` and `\\?\UNC\<server>\<share>\...` -> `\\<server>\<share>\...`.
#[must_use]
pub fn strip_windows_verbatim_str(s: &str) -> std::borrow::Cow<'_, str> {
    if let Some(rest) = s
        .strip_prefix(VERBATIM_PREFIX)
        .or_else(|| s.strip_prefix(VERBATIM_SLASH_PREFIX))
    {
        if let Some(unc_tag) = rest.get(..VERBATIM_UNC_PREFIX_LEN)
            && (unc_tag.eq_ignore_ascii_case(VERBATIM_UNC_BACKSLASH)
                || unc_tag.eq_ignore_ascii_case(VERBATIM_UNC_SLASH))
            && let Some(tail) = rest.get(VERBATIM_UNC_PREFIX_LEN..)
        {
            let clean_tail = tail.trim_start_matches(['\\', '/']);
            if !clean_tail.is_empty() {
                let root = if s.starts_with(VERBATIM_PREFIX) {
                    UNC_BACKSLASH_ROOT
                } else {
                    UNC_SLASH_ROOT
                };
                return std::borrow::Cow::Owned(format!("{root}{clean_tail}"));
            }
        }
        if matches!(
            rest.as_bytes(),
            [drive, b':'] | [drive, b':', b'\\' | b'/', ..] if drive.is_ascii_alphabetic()
        ) {
            return std::borrow::Cow::Borrowed(rest);
        }
    }
    std::borrow::Cow::Borrowed(s)
}

/// Strips Windows extended-length verbatim drive and UNC prefixes from `path`.
///
/// Ensures `Path::starts_with` and component joins interoperate cleanly with non-verbatim paths.
#[must_use]
pub fn strip_windows_verbatim(path: PathBuf) -> PathBuf {
    if let Some(s) = path.to_str() {
        match strip_windows_verbatim_str(s) {
            std::borrow::Cow::Borrowed(borrowed) if borrowed.len() == s.len() => return path,
            stripped => return PathBuf::from(stripped.as_ref()),
        }
    }
    path
}

/// Normalizes a shell-emitted working directory or path string into a canonical [`PathBuf`].
///
/// On Windows, translates Cygwin (`/cygdrive/c/...`) and MSYS/Git Bash (`/c/...`) virtual paths
/// into native Windows drive paths (`C:\...`) and strips verbatim `\\?\` prefixes.
#[must_use]
pub fn normalize_shell_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix(CYGDRIVE_PREFIX)
        && let Some(drive) = rest.chars().next()
        && drive.is_ascii_alphabetic()
    {
        let drive_upper = drive.to_ascii_uppercase();
        if rest.len() == 1 {
            return PathBuf::from(format!(
                "{drive_upper}{WINDOWS_DRIVE_SEPARATOR}{WINDOWS_PATH_SEP}"
            ));
        }
        if rest.as_bytes().get(1) == Some(&(POSIX_PATH_SEP as u8))
            && let Some(sub) = rest.get(1..)
        {
            let replaced = sub.replace(POSIX_PATH_SEP, &WINDOWS_PATH_SEP.to_string());
            return PathBuf::from(format!("{drive_upper}{WINDOWS_DRIVE_SEPARATOR}{replaced}"));
        }
    }
    #[cfg(windows)]
    if trimmed.starts_with(POSIX_PATH_SEP)
        && let Some(drive) = trimmed.chars().nth(1)
        && drive.is_ascii_alphabetic()
    {
        let drive_upper = drive.to_ascii_uppercase();
        if trimmed.len() == 2 {
            return PathBuf::from(format!(
                "{drive_upper}{WINDOWS_DRIVE_SEPARATOR}{WINDOWS_PATH_SEP}"
            ));
        }
        if trimmed.as_bytes().get(2) == Some(&(POSIX_PATH_SEP as u8))
            && let Some(sub) = trimmed.get(2..)
        {
            let replaced = sub.replace(POSIX_PATH_SEP, &WINDOWS_PATH_SEP.to_string());
            return PathBuf::from(format!("{drive_upper}{WINDOWS_DRIVE_SEPARATOR}{replaced}"));
        }
    }
    #[cfg(windows)]
    if trimmed.len() >= 3
        && trimmed.as_bytes().get(1) == Some(&b':')
        && trimmed.as_bytes().get(2) == Some(&(POSIX_PATH_SEP as u8))
        && let Some(drive) = trimmed.chars().next()
        && drive.is_ascii_alphabetic()
        && let Some(sub) = trimmed.get(2..)
    {
        let drive_upper = drive.to_ascii_uppercase();
        let replaced = sub.replace(POSIX_PATH_SEP, &WINDOWS_PATH_SEP.to_string());
        return PathBuf::from(format!("{drive_upper}{WINDOWS_DRIVE_SEPARATOR}{replaced}"));
    }
    strip_windows_verbatim(PathBuf::from(trimmed))
}

/// Canonicalizes `path` via [`std::fs::canonicalize`] and strips any Windows `\\?\` verbatim drive prefix.
///
/// # Errors
/// Returns [`std::io::Error`] if `std::fs::canonicalize` fails.
pub fn canonicalize_clean(path: &Path) -> std::io::Result<PathBuf> {
    path.canonicalize().map(strip_windows_verbatim)
}

/// Expands a leading tilde `~`, `~/`, or `~\` to the user's home directory (or the configured fallback home directory on Android/iOS).
#[must_use]
pub fn expand_tilde(path: &Path) -> PathBuf {
    let path_str = path.to_string_lossy();
    if let Some(stripped) = path_str
        .strip_prefix(TILDE_SLASH_PREFIX)
        .or_else(|| path_str.strip_prefix(TILDE_BACKSLASH_PREFIX))
    {
        let rel = stripped.trim_start_matches(['/', '\\']);
        if rel.is_empty() {
            resolve_home_dir()
        } else {
            resolve_home_dir().join(rel)
        }
    } else if path_str == TILDE_STR {
        resolve_home_dir()
    } else {
        path.to_path_buf()
    }
}

fn try_expand_windows_percent_var_prefix(path_str: &str) -> Option<PathBuf> {
    let after_first = path_str.strip_prefix('%')?;
    let (var_name, tail) = after_first.split_once('%')?;
    if var_name.is_empty()
        || !var_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return None;
    }
    let base = match std::env::var(var_name) {
        Ok(val) if !val.trim().is_empty() => PathBuf::from(val.trim()),
        Ok(_) if var_name.eq_ignore_ascii_case(ENV_USERPROFILE) => resolve_home_dir(),
        Ok(_) => return None,
        Err(err) => {
            tracing::trace!(var = var_name, error = %err, "Windows percent env var unset during denylist expansion");
            if var_name.eq_ignore_ascii_case(ENV_USERPROFILE) {
                resolve_home_dir()
            } else {
                return None;
            }
        }
    };
    let rel = tail.trim_start_matches(['/', '\\']);
    if rel.is_empty() {
        Some(base)
    } else {
        Some(base.join(rel))
    }
}

/// Expands `~`, `~/...`, `~\...`, named-user `~user/...`, and leading `%VAR%\...` paths relative
/// to [`resolve_home_dir`] or host environment variables for conservative security denylist evaluation (`SEC-07`).
#[must_use]
pub fn expand_tilde_for_denylist(path: &Path) -> PathBuf {
    let path_str = path.to_string_lossy();
    if let Some(expanded_env) = try_expand_windows_percent_var_prefix(&path_str) {
        return expanded_env;
    }
    if path_str == TILDE_STR
        || path_str.starts_with(TILDE_SLASH_PREFIX)
        || path_str.starts_with(TILDE_BACKSLASH_PREFIX)
    {
        return expand_tilde(path);
    }
    if let Some(after_tilde) = path_str.strip_prefix('~') {
        let (user_part, rest) = match after_tilde.split_once(['/', '\\']) {
            Some((u, r)) => (u, r.trim_start_matches(['/', '\\'])),
            None => (after_tilde, ""),
        };
        if !user_part.is_empty()
            && user_part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        {
            return if rest.is_empty() {
                resolve_home_dir()
            } else {
                resolve_home_dir().join(rest)
            };
        }
    }
    path.to_path_buf()
}

/// Maximum symlink indirection hops followed during path containment and denylist resolution.
pub const MAX_SYMLINK_RESOLUTION_HOPS: usize = 16;

/// Resolves `.`, `..`, and symlinks along `path` after tilde expansion.
///
/// Fails closed with [`SandboxPathError::ResolutionFailed`] if symlink indirection exceeds
/// [`MAX_SYMLINK_RESOLUTION_HOPS`].
///
/// # Errors
/// Returns [`SandboxPathError::ResolutionFailed`] if symlink indirection exceeds [`MAX_SYMLINK_RESOLUTION_HOPS`].
pub fn try_resolve_path_preserving_nonexistent(path: &Path) -> Result<PathBuf, SandboxPathError> {
    resolve_path_hops(&expand_tilde(path), 0)
}

/// Resolves `.`, `..`, symlinks, and `~`/`~user/...` prefixes for security denylist checks (`SEC-07`).
///
/// # Errors
/// Returns [`SandboxPathError::ResolutionFailed`] if symlink indirection exceeds [`MAX_SYMLINK_RESOLUTION_HOPS`].
pub fn try_resolve_path_for_denylist(path: &Path) -> Result<PathBuf, SandboxPathError> {
    resolve_path_hops(&expand_tilde_for_denylist(path), 0)
}

/// Resolves `.`, `..`, and any existing or dangling symlinks along `path` (after tilde expansion),
/// even when intermediate or leaf components do not yet exist on disk.
#[must_use]
pub fn resolve_path_preserving_nonexistent(path: &Path) -> PathBuf {
    match try_resolve_path_preserving_nonexistent(path) {
        Ok(resolved) => resolved,
        Err(err) => {
            tracing::warn!(
                error = %err,
                path = %path.display(),
                "Symlink hop ceiling reached during path resolution"
            );
            normalize_path(&expand_tilde(path))
        }
    }
}

fn resolve_path_hops(path: &Path, hop: usize) -> Result<PathBuf, SandboxPathError> {
    if hop >= MAX_SYMLINK_RESOLUTION_HOPS {
        return Err(SandboxPathError::ResolutionFailed {
            message: format!(
                "symlink indirection exceeded {MAX_SYMLINK_RESOLUTION_HOPS} hops for '{}'",
                path.display()
            ),
        });
    }
    let mut acc = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(p) => acc.push(Component::Prefix(p)),
            Component::RootDir => acc.push(Component::RootDir),
            Component::CurDir => {}
            Component::ParentDir => {
                match canonicalize_clean(&acc) {
                    Ok(canon) => acc = canon,
                    Err(err) => {
                        tracing::trace!(
                            error = %err,
                            path = %acc.display(),
                            "parent-dir prefix not yet on disk during path resolution"
                        );
                    }
                }
                let can_pop = acc
                    .components()
                    .next_back()
                    .is_some_and(|last| matches!(last, Component::Normal(_)));
                if can_pop {
                    if !acc.pop() {
                        tracing::trace!(
                            path = %acc.display(),
                            "acc.pop returned false while resolving parent component"
                        );
                    }
                } else if !acc
                    .components()
                    .next_back()
                    .is_some_and(|last| matches!(last, Component::RootDir))
                {
                    acc.push(Component::ParentDir);
                }
            }
            Component::Normal(seg) => {
                acc.push(seg);
                match std::fs::symlink_metadata(&acc) {
                    Ok(meta) if meta.file_type().is_symlink() => match std::fs::read_link(&acc) {
                        Ok(link_target) => {
                            let joined = if link_target.is_absolute() {
                                link_target
                            } else {
                                let mut base = acc.clone();
                                if !base.pop() {
                                    tracing::trace!(
                                        path = %base.display(),
                                        "base.pop returned false while resolving relative symlink"
                                    );
                                }
                                base.join(link_target)
                            };
                            acc = resolve_path_hops(&joined, hop + 1)?;
                        }
                        Err(link_err) => {
                            return Err(SandboxPathError::ResolutionFailed {
                                message: format!(
                                    "failed reading symlink target '{}': {link_err}",
                                    acc.display()
                                ),
                            });
                        }
                    },
                    Ok(_) => match canonicalize_clean(&acc) {
                        Ok(canon) => acc = canon,
                        Err(err) => {
                            tracing::trace!(
                                error = %err,
                                path = %acc.display(),
                                "normal component canonicalize skipped"
                            );
                        }
                    },
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => {
                        tracing::trace!(
                            error = %err,
                            path = %acc.display(),
                            "symlink_metadata check failed on path component"
                        );
                    }
                }
            }
        }
    }
    Ok(normalize_path(&acc))
}

/// Normalizes a path by removing redundant `.` and `..` components.
#[must_use]
pub fn normalize_path(path: &Path) -> PathBuf {
    let mut components = Vec::new();
    for component in path.components() {
        match component {
            Component::Prefix(p) => components.push(Component::Prefix(p)),
            Component::RootDir => components.push(Component::RootDir),
            Component::CurDir => {}
            Component::ParentDir => {
                if let Some(last) = components.last() {
                    if matches!(last, Component::Normal(_)) {
                        components.pop();
                    } else if !matches!(last, Component::RootDir) {
                        components.push(Component::ParentDir);
                    }
                } else {
                    components.push(Component::ParentDir);
                }
            }
            Component::Normal(c) => components.push(Component::Normal(c)),
        }
    }
    components.into_iter().collect()
}

#[cfg(not(windows))]
const fn path_matches_denied_platform_fallback(_target: &Path, _denied: &Path) -> bool {
    false
}

#[cfg(windows)]
fn path_matches_denied_platform_fallback(target: &Path, denied: &Path) -> bool {
    let t_has_pref = target
        .components()
        .any(|c| matches!(c, Component::Prefix(_)));
    let d_has_pref = denied
        .components()
        .any(|c| matches!(c, Component::Prefix(_)));
    if t_has_pref != d_has_pref {
        let strip_pref = |p: &Path| -> PathBuf {
            let mut out = PathBuf::new();
            for c in p.components() {
                if !matches!(c, Component::Prefix(_)) {
                    out.push(c.as_os_str());
                }
            }
            out
        };
        let t_stripped = strip_pref(target);
        let d_stripped = strip_pref(denied);
        return t_stripped == d_stripped || t_stripped.starts_with(&d_stripped);
    }
    false
}

/// Returns `true` if `target` equals `denied` or has `denied` as an ancestor prefix,
/// handling platform-specific drive prefixes (e.g. `C:\...` vs `\...` on Windows).
#[must_use]
pub fn path_matches_denied(target: &Path, denied: &Path) -> bool {
    (target == denied || target.starts_with(denied))
        || path_matches_denied_platform_fallback(target, denied)
}

const DENYLIST_GLOB_RECURSIVE_SEG: &str = "**";

fn has_glob_wildcard(raw: &str) -> bool {
    raw.contains('*') || raw.contains('?') || raw.contains('[')
}

fn split_normalized_segments(raw: &str) -> Vec<&str> {
    raw.split(['/', '\\'])
        .filter(|seg| !seg.is_empty() && *seg != CURRENT_DIR_SEGMENT)
        .collect()
}

fn is_rooted_path_str(raw: &str) -> bool {
    raw.starts_with('/') || raw.starts_with('\\') || Path::new(raw).is_absolute()
}

fn strip_recursive_glob_suffix(trimmed: &str) -> Option<&str> {
    let clean = trimmed.trim_end_matches(['/', '\\']);
    clean
        .strip_suffix(RECURSIVE_GLOB_SLASH_SUFFIX)
        .or_else(|| clean.strip_suffix(RECURSIVE_GLOB_BACKSLASH_SUFFIX))
        .map(|prefix| {
            if prefix.is_empty() {
                ROOT_DIR_STR
            } else {
                prefix
            }
        })
}

fn match_path_glob_segments(pat: &[&str], target: &[&str]) -> bool {
    if pat.is_empty() || target.is_empty() {
        return false;
    }
    let cols = target.len().saturating_add(1);
    let mut prev = vec![false; cols];
    if let Some(first) = prev.get_mut(0) {
        *first = true;
    }
    for &p_seg in pat {
        let mut next = vec![false; cols];
        if p_seg == DENYLIST_GLOB_RECURSIVE_SEG {
            let mut reachable = false;
            for (src, dst) in prev.iter().zip(next.iter_mut()) {
                if *src {
                    reachable = true;
                }
                *dst = reachable;
            }
        } else {
            for ((src, &t_seg), dst) in prev.iter().zip(target.iter()).zip(next.iter_mut().skip(1))
            {
                if *src && crate::agent_profiles::glob_match(p_seg, t_seg) {
                    *dst = true;
                }
            }
        }
        prev = next;
    }
    matches!(prev.last(), Some(true))
}

fn path_matches_literal_or_resolved(
    normalized_target: &Path,
    raw_prefix: &Path,
    denied_raw: &str,
) -> bool {
    let lexical_denied = normalize_path(&expand_tilde_for_denylist(raw_prefix));
    if path_matches_denied(normalized_target, &lexical_denied) {
        return true;
    }
    let normalized_denied = match try_resolve_path_for_denylist(raw_prefix) {
        Ok(resolved) => resolved,
        Err(err) => {
            tracing::warn!(
                denied_entry = %denied_raw,
                error = %err,
                "Skipping unresolvable denylist entry during path check"
            );
            return false;
        }
    };
    if path_matches_denied(normalized_target, &normalized_denied) {
        return true;
    }
    match try_resolve_path_for_denylist(normalized_target) {
        Ok(resolved_target) => path_matches_denied(&resolved_target, &normalized_denied),
        Err(err) => {
            tracing::trace!(
                target = %normalized_target.display(),
                error = %err,
                "Target path could not be resolved during denylist symlink check"
            );
            false
        }
    }
}

/// Checks whether a normalized target path matches a hard-denylist entry `denied_raw`.
///
/// Supports literal path prefixes (with tilde and symlink resolution via
/// [`try_resolve_path_for_denylist`]), trailing recursive globs (`dir/**`), and
/// bounded `O(P * T)` component-level glob patterns (`**`, `*`, `?`, `[...]`).
#[must_use]
pub fn path_matches_denylist_entry(normalized_target: &Path, denied_raw: &str) -> bool {
    let trimmed = denied_raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    if !has_glob_wildcard(trimmed) {
        return path_matches_literal_or_resolved(normalized_target, Path::new(trimmed), trimmed);
    }
    if let Some(prefix) = strip_recursive_glob_suffix(trimmed)
        && !has_glob_wildcard(prefix)
    {
        return path_matches_literal_or_resolved(normalized_target, Path::new(prefix), trimmed);
    }
    let expanded_pat = expand_tilde_for_denylist(Path::new(trimmed));
    let pat_str = expanded_pat.to_string_lossy();
    let pat_segs = split_normalized_segments(&pat_str);
    let target_str = normalized_target.to_string_lossy();
    let target_segs = split_normalized_segments(&target_str);
    let any_depth_prefix = pat_segs.first() == Some(&DENYLIST_GLOB_RECURSIVE_SEG);
    if !any_depth_prefix && is_rooted_path_str(&pat_str) != is_rooted_path_str(&target_str) {
        return false;
    }
    match_path_glob_segments(&pat_segs, &target_segs)
}

/// Maximum symlink traversal depth for path confinement checks.
pub const MAX_SYMLINK_DEPTH: usize = 32;

/// Reason why a sandboxed filesystem path resolution failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SandboxPathError {
    /// Path contains forbidden NUL (`\0`) byte or is empty.
    #[error("invalid input: {reason}")]
    InvalidInput {
        /// Detailed reason string.
        reason: String,
    },
    /// Path attempts directory traversal (`..`), escapes the sandbox root, or resolves outside the sandbox via symlink.
    #[error("sandbox escape detected: {reason}")]
    EscapeDetected {
        /// Detailed reason string.
        reason: String,
    },
    /// Symlink loop, unreadable symlink, or canonicalization I/O failure.
    #[error("resolution failed: {message}")]
    ResolutionFailed {
        /// Detailed message string.
        message: String,
    },
    /// No existing ancestor directory could be found for a non-existent target path.
    #[error("base not found: {detail}")]
    BaseNotFound {
        /// Detailed message string.
        detail: String,
    },
}

/// Canonical 6-step filesystem path resolver and sandbox confinement validator (`docs/agent_core.md` §1.1.2).
///
/// Validates that `raw_path`:
/// 1. Contains no NUL (`\0`) bytes and is non-empty.
/// 2. Contains no directory traversal (`..`) components.
/// 3. Resolves within `canonical_root` (both relative and absolute inputs).
/// 4. Resolves symlinks (up to [`MAX_SYMLINK_DEPTH`]) and verifies targets remain within `canonical_root`.
/// 5. Resolves existing files via `canonicalize` and verifies prefix confinement.
/// 6. For non-existent target paths, walks up to the deepest existing ancestor, resolves symlinks/canonical path,
///    and reconstructs the target path within `canonical_root`.
///
/// # Errors
/// Returns [`SandboxPathError`] if validation, confinement, or resolution fails.
pub fn resolve_sandboxed_path(
    canonical_root: &Path,
    raw_path: &str,
) -> Result<PathBuf, SandboxPathError> {
    if raw_path.contains('\0') {
        return Err(SandboxPathError::InvalidInput {
            reason: "path contains forbidden NUL (\\0) byte".to_owned(),
        });
    }

    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err(SandboxPathError::InvalidInput {
            reason: "path cannot be empty".to_owned(),
        });
    }

    let clean_root = strip_windows_verbatim(canonical_root.to_path_buf());
    let canonical_root = clean_root.as_path();
    let clean_input = strip_windows_verbatim(PathBuf::from(trimmed));
    let input_path = clean_input.as_path();

    for comp in input_path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(SandboxPathError::EscapeDetected {
                reason: format!("directory traversal ('..') is strictly forbidden: '{trimmed}'"),
            });
        }
    }

    let candidate_path = if input_path.is_absolute() || input_path.has_root() {
        if !input_path.starts_with(canonical_root) && !canonical_root.exists() {
            return Err(SandboxPathError::EscapeDetected {
                reason: format!(
                    "absolute path '{trimmed}' is outside sandbox root '{}'",
                    canonical_root.display()
                ),
            });
        }
        input_path.to_path_buf()
    } else {
        canonical_root.join(input_path)
    };

    match std::fs::symlink_metadata(&candidate_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                resolve_symlink_target(&candidate_path, canonical_root)
            } else {
                resolve_existing_target(&candidate_path, canonical_root)
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, path = %candidate_path.display(), "path does not exist yet");
            resolve_non_existing_target(&candidate_path, canonical_root)
        }
    }
}

fn resolve_symlink_target(
    candidate_path: &Path,
    canonical_root: &Path,
) -> Result<PathBuf, SandboxPathError> {
    match canonicalize_clean(candidate_path) {
        Ok(canon) => {
            if !canon.starts_with(canonical_root) {
                return Err(SandboxPathError::EscapeDetected {
                    reason: format!(
                        "resolved symlink target '{}' escapes sandbox root '{}'",
                        canon.display(),
                        canonical_root.display()
                    ),
                });
            }
            Ok(canon)
        }
        Err(canon_err) => {
            tracing::trace!(error = %canon_err, "failed to canonicalize directly, following symlink chain");
            let mut current = candidate_path.to_path_buf();
            for _ in 0..MAX_SYMLINK_DEPTH {
                let target = std::fs::read_link(&current).map_err(|err| {
                    SandboxPathError::ResolutionFailed {
                        message: format!(
                            "failed to read dangling symlink '{}': {err}",
                            current.display()
                        ),
                    }
                })?;
                let resolved_target = if target.is_absolute() || target.has_root() {
                    strip_windows_verbatim(target)
                } else {
                    current.parent().unwrap_or(canonical_root).join(target)
                };
                match canonicalize_clean(&resolved_target) {
                    Ok(canon) => {
                        if !canon.starts_with(canonical_root) {
                            return Err(SandboxPathError::EscapeDetected {
                                reason: format!(
                                    "resolved symlink target '{}' escapes sandbox root '{}'",
                                    canon.display(),
                                    canonical_root.display()
                                ),
                            });
                        }
                        return Ok(canon);
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, path = %resolved_target.display(), "symlink target not directly canonicalizable");
                    }
                }
                match std::fs::symlink_metadata(&resolved_target) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            current = resolved_target;
                            continue;
                        }
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, path = %resolved_target.display(), "symlink target metadata unavailable");
                    }
                }
                return resolve_non_existing_target(&resolved_target, canonical_root);
            }
            Err(SandboxPathError::ResolutionFailed {
                message: format!(
                    "symlink loop detected while resolving '{}'",
                    candidate_path.display()
                ),
            })
        }
    }
}

fn resolve_existing_target(
    candidate_path: &Path,
    canonical_root: &Path,
) -> Result<PathBuf, SandboxPathError> {
    let canon =
        canonicalize_clean(candidate_path).map_err(|err| SandboxPathError::ResolutionFailed {
            message: format!(
                "canonicalization failed for '{}': {err}",
                candidate_path.display()
            ),
        })?;

    if !canon.starts_with(canonical_root) {
        return Err(SandboxPathError::EscapeDetected {
            reason: format!(
                "resolved path '{}' escapes sandbox root '{}'",
                canon.display(),
                canonical_root.display()
            ),
        });
    }

    Ok(canon)
}

fn check_and_build_target(
    canon_ancestor: &Path,
    rel_components: &[&std::ffi::OsStr],
    canonical_root: &Path,
) -> Result<PathBuf, SandboxPathError> {
    if !canon_ancestor.starts_with(canonical_root) {
        return Err(SandboxPathError::EscapeDetected {
            reason: format!(
                "ancestor directory '{}' escapes sandbox root '{}'",
                canon_ancestor.display(),
                canonical_root.display()
            ),
        });
    }

    let mut resolved = canon_ancestor.to_path_buf();
    for comp in rel_components.iter().rev() {
        resolved.push(comp);
    }

    if !resolved.starts_with(canonical_root) {
        return Err(SandboxPathError::EscapeDetected {
            reason: format!(
                "constructed path '{}' escapes sandbox root '{}'",
                resolved.display(),
                canonical_root.display()
            ),
        });
    }

    Ok(resolved)
}

fn resolve_non_existing_target(
    candidate_path: &Path,
    canonical_root: &Path,
) -> Result<PathBuf, SandboxPathError> {
    let mut existing_ancestor = candidate_path.parent();
    let mut rel_components = Vec::new();

    if let Some(file_name) = candidate_path.file_name() {
        rel_components.push(file_name);
    }

    while let Some(ancestor) = existing_ancestor {
        match std::fs::symlink_metadata(ancestor) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    let resolved_ancestor = resolve_symlink_target(ancestor, canonical_root)?;
                    return check_and_build_target(
                        &resolved_ancestor,
                        &rel_components,
                        canonical_root,
                    );
                }
                let canon_ancestor = canonicalize_clean(ancestor).map_err(|err| {
                    SandboxPathError::ResolutionFailed {
                        message: format!(
                            "failed to canonicalize ancestor '{}': {err}",
                            ancestor.display()
                        ),
                    }
                })?;

                return check_and_build_target(&canon_ancestor, &rel_components, canonical_root);
            }
            Err(err) => {
                tracing::trace!(error = %err, path = %ancestor.display(), "ancestor metadata unavailable");
            }
        }

        if let Some(file_name) = ancestor.file_name() {
            rel_components.push(file_name);
        }
        existing_ancestor = ancestor.parent();
    }

    if !canonical_root.exists() {
        let normalized = normalize_path(candidate_path);
        if !normalized.starts_with(canonical_root) {
            return Err(SandboxPathError::EscapeDetected {
                reason: format!("path escapes '{}'", canonical_root.display()),
            });
        }
        return Ok(normalized);
    }

    Err(SandboxPathError::BaseNotFound {
        detail: format!(
            "unable to find existing base directory for path '{}'",
            candidate_path.display()
        ),
    })
}

/// Validates that a user-supplied path string does not contain null bytes
/// and resolves within the allowed `base_root` directory.
///
/// # Errors
/// Returns [`ConfigError::UnresolvableAllowlistEntry`] if path escapes `base_root`.
pub fn sanitize_path(base_root: &Path, user_path: &str) -> Result<PathBuf, ConfigError> {
    let canon_base = match canonicalize_clean(base_root) {
        Ok(c) => c,
        Err(err) => {
            tracing::trace!("base_root canonicalize failed: {err}");
            normalize_path(base_root)
        }
    };

    resolve_sandboxed_path(&canon_base, user_path).map_err(|err| match err {
        SandboxPathError::InvalidInput { reason } | SandboxPathError::EscapeDetected { reason } => {
            ConfigError::UnresolvableAllowlistEntry {
                path: user_path.to_owned(),
                reason,
            }
        }
        SandboxPathError::ResolutionFailed { message } => ConfigError::UnresolvableAllowlistEntry {
            path: user_path.to_owned(),
            reason: message,
        },
        SandboxPathError::BaseNotFound { detail } => ConfigError::UnresolvableAllowlistEntry {
            path: user_path.to_owned(),
            reason: detail,
        },
    })
}

/// Validates and normalizes a storage directory path string.
///
/// # Errors
/// Returns [`ConfigError::UnresolvableAllowlistEntry`] if path contains null bytes, is empty, or attempts traversal.
pub fn validate_store_dir(store_dir_str: &str) -> Result<PathBuf, ConfigError> {
    let trimmed = store_dir_str.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::UnresolvableAllowlistEntry {
            path: store_dir_str.to_owned(),
            reason: "store directory path cannot be empty".to_owned(),
        });
    }
    if trimmed.contains('\0') {
        return Err(ConfigError::UnresolvableAllowlistEntry {
            path: store_dir_str.to_owned(),
            reason: "store directory path contains null byte".to_owned(),
        });
    }
    let p = PathBuf::from(trimmed);
    for comp in p.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(ConfigError::UnresolvableAllowlistEntry {
                path: store_dir_str.to_owned(),
                reason: "directory traversal ('..') is forbidden in store directory".to_owned(),
            });
        }
    }
    match canonicalize_clean(&p) {
        Ok(canon) => Ok(canon),
        Err(err) => {
            tracing::trace!("validate_store_dir canonicalize failed: {err}");
            Ok(normalize_path(&p))
        }
    }
}

#[cfg(test)]
mod denylist_glob_tests {
    use std::path::Path;

    use super::path_matches_denylist_entry;

    #[test]
    fn literal_and_glob_denylist_entries_match_expected_paths() {
        assert!(path_matches_denylist_entry(
            Path::new("forbidden_dir/secret.bin"),
            "forbidden_dir/**"
        ));
        assert!(path_matches_denylist_entry(
            Path::new("forbidden_dir/nested/deep/secret.bin"),
            "forbidden_dir/**"
        ));
        assert!(path_matches_denylist_entry(
            Path::new("forbidden_dir"),
            "forbidden_dir/**"
        ));
        assert!(!path_matches_denylist_entry(
            Path::new("artifacts/blob.bin"),
            "forbidden_dir/**"
        ));
        assert!(path_matches_denylist_entry(
            Path::new("/etc/passwd"),
            "/etc/**"
        ));
        assert!(!path_matches_denylist_entry(
            Path::new("/tmp/etc/passwd"),
            "/etc/**"
        ));
        assert!(path_matches_denylist_entry(
            Path::new("keys/priv.pem"),
            "keys/*.pem"
        ));
        assert!(!path_matches_denylist_entry(
            Path::new("keys/sub/priv.pem"),
            "keys/*.pem"
        ));
        assert!(!path_matches_denylist_entry(
            Path::new("keys/readme.txt"),
            "keys/*.pem"
        ));
        assert!(path_matches_denylist_entry(
            Path::new("/workspace/app/.env"),
            "**/.env"
        ));
        assert!(path_matches_denylist_entry(Path::new(".env"), "**/.env"));
        assert!(!path_matches_denylist_entry(
            Path::new("/workspace/safe.txt"),
            ""
        ));
    }

    #[cfg(unix)]
    #[test]
    fn denylist_matches_both_lexical_and_canonical_symlink_prefixes() -> std::io::Result<()> {
        let dir = tempfile::tempdir()?;
        let real_root = dir.path().join("private_var");
        let link_root = dir.path().join("var");
        let real_dir = real_root.join("real_etc");
        let link_dir = real_root.join("etc");
        std::fs::create_dir_all(&real_dir)?;
        std::fs::write(real_dir.join("passwd"), b"root")?;
        std::os::unix::fs::symlink(&real_root, &link_root)?;
        std::os::unix::fs::symlink(&real_dir, &link_dir)?;

        let aliased_link_dir = link_root.join("etc");
        let aliased_real_dir = link_root.join("real_etc");
        let canon_real_dir = std::fs::canonicalize(&real_dir)?;

        for denied in [
            format!("{}/**", aliased_link_dir.display()),
            aliased_link_dir.to_string_lossy().into_owned(),
        ] {
            assert!(path_matches_denylist_entry(
                &aliased_link_dir.join("passwd"),
                &denied
            ));
            assert!(path_matches_denylist_entry(
                &aliased_real_dir.join("passwd"),
                &denied
            ));
            assert!(path_matches_denylist_entry(
                &canon_real_dir.join("passwd"),
                &denied
            ));
        }
        Ok(())
    }
}
