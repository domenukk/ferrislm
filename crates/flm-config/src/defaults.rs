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

pub(crate) fn default_denylist_paths() -> Vec<String> {
    vec![
        "~/.ssh".to_owned(),
        "~/.local/share/flm/ssh_vault".to_owned(),
        "~/.gnupg".to_owned(),
        "~/.aws".to_owned(),
        "~/.config/gcloud".to_owned(),
        "/etc".to_owned(),
    ]
}

pub(crate) fn default_shell_command_patterns() -> Vec<String> {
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

pub(crate) fn default_shell_deny_patterns() -> Vec<String> {
    vec![
        "rm -rf /*".to_owned(),
        "mkfs*".to_owned(),
        "dd if=*".to_owned(),
        ":(){ :|:& };:".to_owned(),
    ]
}
