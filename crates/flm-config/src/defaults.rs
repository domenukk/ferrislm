#![forbid(unsafe_code)]
//! Default fallback collections and paths for flm configuration schemas.

use super::schema::DEFAULT_APP_LOCAL_ROOT;

/// Canonical default slot capacity for LRU streaming benchmarks (`docs/design/conformance_and_benchmarks.md` §9.12.2, `L79.C.3`).
pub const DEFAULT_BENCH_SLOTS: usize = 64;

/// Default loopback HTTP server port (`8080`).
pub const DEFAULT_SERVER_PORT: u16 = 8080;

pub(crate) fn default_app_local_root() -> String {
    DEFAULT_APP_LOCAL_ROOT.to_owned()
}

/// Platform-aware default filesystem denylist paths (`is_windows == true` for Windows hosts).
#[must_use]
pub fn default_denylist_paths_for_platform(is_windows: bool) -> Vec<String> {
    if is_windows {
        vec![
            r"%USERPROFILE%\.ssh".to_owned(),
            "~/.ssh".to_owned(),
            r"%LOCALAPPDATA%\ferrislm\ssh_vault".to_owned(),
            r"%LOCALAPPDATA%\flm\ssh_vault".to_owned(),
            r"%APPDATA%\gnupg".to_owned(),
            "~/.gnupg".to_owned(),
            r"%USERPROFILE%\.aws".to_owned(),
            "~/.aws".to_owned(),
            r"%APPDATA%\gcloud".to_owned(),
            r"C:\Windows\System32\config".to_owned(),
            r"C:\Windows\System32\drivers\etc".to_owned(),
        ]
    } else {
        vec![
            "~/.ssh".to_owned(),
            "~/.local/share/flm/ssh_vault".to_owned(),
            "~/.gnupg".to_owned(),
            "~/.aws".to_owned(),
            "~/.config/gcloud".to_owned(),
            "/etc".to_owned(),
        ]
    }
}

pub(crate) fn default_denylist_paths() -> Vec<String> {
    default_denylist_paths_for_platform(cfg!(windows))
}

/// Platform-aware default `[shell].command_patterns` read-only allowlist (`is_windows == true` for Windows hosts).
#[must_use]
pub fn default_shell_command_patterns_for_platform(is_windows: bool) -> Vec<String> {
    if is_windows {
        vec![
            "dir *".to_owned(),
            "dir".to_owned(),
            "cd".to_owned(),
            "type *".to_owned(),
            "findstr *".to_owned(),
            "where *".to_owned(),
            "tree *".to_owned(),
            "certutil -hashfile *".to_owned(),
            "Get-ChildItem *".to_owned(),
            "Get-ChildItem".to_owned(),
            "Get-Location".to_owned(),
            "Get-Content *".to_owned(),
            "Select-String *".to_owned(),
            "Get-FileHash *".to_owned(),
            "Measure-Object *".to_owned(),
            "Get-Item *".to_owned(),
            "ls *".to_owned(),
            "pwd".to_owned(),
            "rg *".to_owned(),
            "grep *".to_owned(),
            "fd *".to_owned(),
            "cat *".to_owned(),
            "head *".to_owned(),
            "tail *".to_owned(),
            "wc *".to_owned(),
            "stat *".to_owned(),
            "jq *".to_owned(),
            "sha256sum *".to_owned(),
            "git status*".to_owned(),
            "git diff*".to_owned(),
            "git log*".to_owned(),
            "jj status*".to_owned(),
            "jj st*".to_owned(),
            "jj diff*".to_owned(),
            "jj log*".to_owned(),
            "jj show*".to_owned(),
            "cargo check*".to_owned(),
            "cargo test*".to_owned(),
        ]
    } else {
        vec![
            "ls *".to_owned(),
            "pwd".to_owned(),
            "rg *".to_owned(),
            "grep *".to_owned(),
            "fd *".to_owned(),
            "find *".to_owned(),
            "cat *".to_owned(),
            "head *".to_owned(),
            "tail *".to_owned(),
            "wc *".to_owned(),
            "stat *".to_owned(),
            "tree *".to_owned(),
            "du *".to_owned(),
            "jq *".to_owned(),
            "sha256sum *".to_owned(),
            "shasum *".to_owned(),
            "git status*".to_owned(),
            "git diff*".to_owned(),
            "git log*".to_owned(),
            "jj status*".to_owned(),
            "jj st*".to_owned(),
            "jj diff*".to_owned(),
            "jj log*".to_owned(),
            "jj show*".to_owned(),
            "cargo check*".to_owned(),
            "cargo test*".to_owned(),
        ]
    }
}

pub(crate) fn default_shell_command_patterns() -> Vec<String> {
    default_shell_command_patterns_for_platform(cfg!(windows))
}

/// Platform-aware default `[shell].deny_patterns` hard-blocked destructive shell globs.
#[must_use]
pub fn default_shell_deny_patterns_for_platform(is_windows: bool) -> Vec<String> {
    if is_windows {
        vec![
            "format *".to_owned(),
            "diskpart*".to_owned(),
            r"rd /s /q C:\*".to_owned(),
            r"rmdir /s /q C:\*".to_owned(),
            r"del /f /s /q C:\*".to_owned(),
            r"Remove-Item -Recurse -Force C:\*".to_owned(),
            "Clear-Disk*".to_owned(),
            "rm -rf /*".to_owned(),
        ]
    } else {
        vec![
            "rm -rf /*".to_owned(),
            "mkfs*".to_owned(),
            "dd if=*".to_owned(),
            ":(){ :|:& };:".to_owned(),
        ]
    }
}

pub(crate) fn default_shell_deny_patterns() -> Vec<String> {
    default_shell_deny_patterns_for_platform(cfg!(windows))
}
