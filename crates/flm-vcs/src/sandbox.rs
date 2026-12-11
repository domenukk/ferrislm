//! OS Kernel Path Containment Sandbox (`WorkspaceContainmentSandbox`, `L64.6`)
//! for `run_command` subprocesses and `BoxVfs` command execution.

use flm_box::{
    BoxEnv, BoxVfs, CommandOutput, PATH_SEP_CHAR, ROOT_SLASH, decode_dollar_quoted_spans,
    execute_pipeline, normalize_vfs_path, rewrite_escaped_slash_parent_segments,
    tokenize_shell_words, unescape_posix_backslashes,
};
use serde::{Deserialize, Serialize};

use crate::engine::VcsError;
pub use crate::ssh::FORBIDDEN_AGENT_SSH_READ_PATTERNS;

/// Linux Landlock LSM filesystem write-file access flag (`1 << 1`).
pub const LANDLOCK_ACCESS_FS_WRITE_FILE: u64 = 1 << 1;
/// Linux Landlock LSM filesystem read-file access flag (`1 << 2`).
pub const LANDLOCK_ACCESS_FS_READ_FILE: u64 = 1 << 2;
/// Linux Landlock LSM filesystem read-dir access flag (`1 << 3`).
pub const LANDLOCK_ACCESS_FS_READ_DIR: u64 = 1 << 3;
/// Linux Landlock LSM filesystem remove-dir access flag (`1 << 4`).
pub const LANDLOCK_ACCESS_FS_REMOVE_DIR: u64 = 1 << 4;
/// Linux Landlock LSM filesystem remove-file access flag (`1 << 5`).
pub const LANDLOCK_ACCESS_FS_REMOVE_FILE: u64 = 1 << 5;
/// Linux Landlock LSM filesystem make-dir access flag (`1 << 7`).
pub const LANDLOCK_ACCESS_FS_MAKE_DIR: u64 = 1 << 7;
/// Linux Landlock LSM filesystem make-regular-file access flag (`1 << 8`).
pub const LANDLOCK_ACCESS_FS_MAKE_REG: u64 = 1 << 8;
/// Linux Landlock LSM filesystem truncate access flag (`1 << 14`).
pub const LANDLOCK_ACCESS_FS_TRUNCATE: u64 = 1 << 14;

/// Combined Landlock write-containment bitmask restricted to `workspace_root` and `/tmp/flm-turn-<id>`.
pub const LANDLOCK_CONTAINMENT_WRITE_MASK: u64 = LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_MAKE_REG
    | LANDLOCK_ACCESS_FS_MAKE_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_FILE
    | LANDLOCK_ACCESS_FS_REMOVE_DIR
    | LANDLOCK_ACCESS_FS_TRUNCATE;

/// POSIX error code string reported when a write escapes the sandbox (`Permission denied`).
pub const SANDBOX_ERRNO_EACCES: &str = "EACCES";

const FORBIDDEN_BROAD_CONTAINMENT_ROOTS: &[&str] =
    &[ROOT_SLASH, "/private", "/tmp", "/private/tmp"];

fn is_forbidden_broad_containment_root(dir: &str) -> bool {
    FORBIDDEN_BROAD_CONTAINMENT_ROOTS.contains(&dir)
}

fn is_macos_private_firmlink_path(dir: &str) -> bool {
    let Some(rest) = dir.strip_prefix("/private/") else {
        return false;
    };
    let top_seg = rest.split('/').next().unwrap_or("");
    matches!(top_seg, "tmp" | "var" | "etc")
}

fn is_macos_root_firmlink_path(dir: &str) -> bool {
    let Some(rest) = dir.strip_prefix('/') else {
        return false;
    };
    let top_seg = rest.split('/').next().unwrap_or("");
    matches!(top_seg, "tmp" | "var" | "etc")
}

fn is_protected_git_write_path(canonical: &str) -> bool {
    let lower = canonical.to_ascii_lowercase();
    lower.ends_with("/.git/config")
        || lower.contains("/.git/config/")
        || lower.ends_with("/.git/hooks")
        || lower.contains("/.git/hooks/")
}

const SHELL_GROUPING_OPERATORS: &[char] = &['(', ')', '{', '}', ';', ',', '|', '&'];

fn match_forbidden_secret_segment_name(seg: &str) -> Option<&'static str> {
    match seg {
        ".ssh" => Some(".ssh"),
        ".aws" => Some(".aws"),
        ".gnupg" => Some(".gnupg"),
        ".kube" => Some(".kube"),
        "ssh_vault" => Some("ssh_vault"),
        "flm-ssh-vault" => Some("flm-ssh-vault"),
        ".netrc" => Some(".netrc"),
        ".git-credentials" => Some(".git-credentials"),
        _ if seg.starts_with("flm-ssh-broker-") => Some("flm-ssh-broker-"),
        _ if seg.starts_with("sshkey-") => Some("sshkey-"),
        _ => None,
    }
}

fn token_references_forbidden_secret_segment(tok: &str) -> Option<&'static str> {
    let trimmed_group = tok.trim_matches(SHELL_GROUPING_OPERATORS);
    let stripped_redir = trimmed_group
        .trim_start_matches(|c: char| c.is_ascii_digit())
        .trim_start_matches(['<', '>']);
    let value_part = stripped_redir
        .split_once('=')
        .map_or(stripped_redir, |(_lhs, rhs)| rhs);
    let last_value_part = stripped_redir
        .rsplit_once('=')
        .map_or(value_part, |(_lhs, rhs)| rhs);
    let unescaped_value_part = unescape_posix_backslashes(value_part);
    let bs_stripped_redir: String = stripped_redir.chars().filter(|&c| c != '\\').collect();
    let bs_stripped_value: String = value_part.chars().filter(|&c| c != '\\').collect();
    let short_flag_stripped = if !value_part.starts_with("--") && value_part.len() > 2 {
        value_part
            .strip_prefix("-i")
            .or_else(|| value_part.strip_prefix("-f"))
            .or_else(|| value_part.strip_prefix("-F"))
            .unwrap_or(value_part)
    } else {
        value_part
    };

    for candidate in [
        tok,
        trimmed_group,
        stripped_redir,
        value_part,
        last_value_part,
        unescaped_value_part.as_str(),
        bs_stripped_redir.as_str(),
        bs_stripped_value.as_str(),
        short_flag_stripped,
    ] {
        for raw_seg in candidate.split(['/', '\\']) {
            let trimmed_seg = raw_seg
                .trim()
                .trim_matches(SHELL_GROUPING_OPERATORS)
                .to_ascii_lowercase();
            if let Some(matched) = match_forbidden_secret_segment_name(&trimmed_seg) {
                return Some(matched);
            }
            for sub_seg in raw_seg.split(SHELL_GROUPING_OPERATORS) {
                let clean = sub_seg.trim().to_ascii_lowercase();
                if let Some(matched) = match_forbidden_secret_segment_name(&clean) {
                    return Some(matched);
                }
            }
        }
    }
    None
}
const DEFAULT_TURN_TMP_DIR: &str = "/tmp/flm-turn-default";
const TURN_TMP_PREFIX: &str = "/tmp/flm-turn-";

fn sanitize_turn_id_segment(turn_id: &str) -> String {
    let mut out = String::with_capacity(turn_id.len());
    for ch in turn_id.trim().chars() {
        match ch {
            '\0' | '\r' | '\n' => {}
            '/' => out.push('_'),
            other => out.push(other),
        }
    }
    out
}

/// Escapes `raw` for safe interpolation inside a `macOS` `Seatbelt` `SBPL` string literal (`L177.A.2`).
///
/// Strips NUL (`\0`) and CR/LF (`\r`, `\n`) bytes and escapes `\` -> `\\` and `"` -> `\"` so
/// workspace paths or `turn_id` values can never inject `SBPL` forms such as `(allow default)`
/// or `(subpath "/")`.
#[must_use]
pub fn escape_sbpl_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\0' | '\r' | '\n' => {}
            '\\' => out.push_str(r"\\"),
            '"' => out.push_str(r#"\""#),
            other => out.push(other),
        }
    }
    out
}

/// Platform containment backend selected by [`WorkspaceContainmentSandbox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SandboxPlatformBackend {
    /// Linux Landlock LSM (`LANDLOCK_ACCESS_FS_WRITE_FILE | MAKE_REG | REMOVE_FILE | TRUNCATE`).
    LinuxLandlock,
    /// macOS Seatbelt (`sandbox_init` SBPL `(deny file-write*)` profile).
    MacOsSeatbelt,
    /// Windows Job Object + Restricted Integrity Token write ACLs.
    WindowsJobObjectAcl,
    /// In-process `BoxVfs` canonical root lock (iOS, Android, WebAssembly).
    BoxVfsContainment,
}

/// Kernel and VFS path containment sandbox (`L64.6`) guaranteeing that no `run_command`
/// invocation can write outside `workspace_root` (or the turn-scoped `/tmp/flm-turn-<id>` directory).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceContainmentSandbox {
    workspace_root: String,
    ephemeral_turn_tmp_dir: String,
    landlock_write_access_mask: u64,
    platform_backend: SandboxPlatformBackend,
    #[serde(default)]
    allow_root_containment: bool,
}

impl WorkspaceContainmentSandbox {
    /// Creates a new `WorkspaceContainmentSandbox` confining writes to `workspace_root`
    /// and `/tmp/flm-turn-<turn_id>`.
    #[must_use]
    pub fn new(workspace_root: &str, turn_id: &str) -> Self {
        let canonical_root = match normalize_vfs_path(ROOT_SLASH, workspace_root) {
            Ok(path) => path,
            Err(err) => {
                tracing::debug!(error = %err, workspace_root, "Failed to normalize workspace root; falling back to /workspace");
                "/workspace".to_owned()
            }
        };
        let clean_turn = sanitize_turn_id_segment(turn_id);
        let ephemeral_turn_tmp_dir = if clean_turn.is_empty() {
            DEFAULT_TURN_TMP_DIR.to_owned()
        } else {
            format!("{TURN_TMP_PREFIX}{clean_turn}")
        };
        Self {
            workspace_root: canonical_root,
            ephemeral_turn_tmp_dir,
            landlock_write_access_mask: LANDLOCK_CONTAINMENT_WRITE_MASK,
            platform_backend: detect_platform_backend(),
            allow_root_containment: false,
        }
    }

    /// Explicitly configures whether `/` (`ROOT_SLASH`) is permitted as a containment root.
    #[must_use]
    pub const fn with_allow_root_containment(mut self, allow: bool) -> Self {
        self.allow_root_containment = allow;
        self
    }

    /// Returns the canonical workspace root directory governed by this sandbox.
    #[must_use]
    pub fn workspace_root(&self) -> &str {
        &self.workspace_root
    }

    /// Returns the ephemeral `/tmp/flm-turn-<id>` scratch path permitted for temporary build artifacts.
    #[must_use]
    pub fn ephemeral_turn_tmp_dir(&self) -> &str {
        &self.ephemeral_turn_tmp_dir
    }

    /// Returns the active Linux Landlock write-access bitmask (always includes [`LANDLOCK_ACCESS_FS_WRITE_FILE`]).
    #[must_use]
    pub const fn landlock_write_access_mask(&self) -> u64 {
        self.landlock_write_access_mask
    }

    /// Returns the active platform containment backend.
    #[must_use]
    pub const fn platform_backend(&self) -> SandboxPlatformBackend {
        self.platform_backend
    }

    /// Generates the `macOS` `Seatbelt` (`sandbox_init`) `SBPL` profile restricting `file-write*`
    /// strictly to `workspace_root` (excluding `/` unless `allow_root_containment` is enabled),
    /// `ephemeral_turn_tmp_dir`, and safe character devices, while explicitly denying reads to
    /// `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, and `/etc/ssh` and blocking `.git/hooks` writes.
    #[must_use]
    pub fn generate_seatbelt_profile(&self) -> String {
        let mut allow_subpaths = Vec::new();
        let mut deny_write_protected = Vec::new();
        for (dir, is_workspace_root) in [
            (&self.workspace_root, true),
            (&self.ephemeral_turn_tmp_dir, false),
        ] {
            if is_forbidden_broad_containment_root(dir.as_str()) && !self.allow_root_containment {
                continue;
            }
            let escaped_dir = escape_sbpl_literal(dir);
            allow_subpaths.push(format!("(subpath \"{escaped_dir}\")"));
            if is_workspace_root && !is_forbidden_broad_containment_root(dir.as_str()) {
                let clean_ws = escaped_dir.trim_end_matches('/');
                deny_write_protected.push(format!("(subpath \"{clean_ws}/.git/hooks\")"));
                deny_write_protected.push(format!("(literal \"{clean_ws}/.git/config\")"));
                deny_write_protected.push(format!("(subpath \"{clean_ws}/.git/config\")"));
            }
            if is_macos_private_firmlink_path(dir.as_str())
                && let Some(stripped) = dir.strip_prefix("/private")
                && (!is_forbidden_broad_containment_root(stripped) || self.allow_root_containment)
            {
                let escaped_stripped = escape_sbpl_literal(stripped);
                allow_subpaths.push(format!("(subpath \"{escaped_stripped}\")"));
                if is_workspace_root && !is_forbidden_broad_containment_root(stripped) {
                    let clean_ws = escaped_stripped.trim_end_matches('/');
                    deny_write_protected.push(format!("(subpath \"{clean_ws}/.git/hooks\")"));
                    deny_write_protected.push(format!("(literal \"{clean_ws}/.git/config\")"));
                    deny_write_protected.push(format!("(subpath \"{clean_ws}/.git/config\")"));
                }
            } else if is_macos_root_firmlink_path(dir.as_str()) {
                let priv_alias = format!("/private{dir}");
                if !is_forbidden_broad_containment_root(&priv_alias) || self.allow_root_containment
                {
                    let escaped_priv = escape_sbpl_literal(&priv_alias);
                    allow_subpaths.push(format!("(subpath \"{escaped_priv}\")"));
                    if is_workspace_root && !is_forbidden_broad_containment_root(&priv_alias) {
                        let clean_ws = escaped_priv.trim_end_matches('/');
                        deny_write_protected.push(format!("(subpath \"{clean_ws}/.git/hooks\")"));
                        deny_write_protected.push(format!("(literal \"{clean_ws}/.git/config\")"));
                        deny_write_protected.push(format!("(subpath \"{clean_ws}/.git/config\")"));
                    }
                }
            }
        }
        let subpaths_suffix = if allow_subpaths.is_empty() {
            String::new()
        } else {
            format!(" {}", allow_subpaths.join(" "))
        };
        let hooks_deny_line = if deny_write_protected.is_empty() {
            String::new()
        } else {
            format!("(deny file-write* {})\n", deny_write_protected.join(" "))
        };
        let macos_users_prefix = concat!("/", "Users");
        format!(
            "(version 1)\n(allow default)\n(deny file-read* (regex #\"^{macos_users_prefix}/[^/]+/\\.ssh(/|$)\") (regex #\"^{macos_users_prefix}/[^/]+/\\.aws(/|$)\") (regex #\"^{macos_users_prefix}/[^/]+/\\.gnupg(/|$)\") (regex #\"^{macos_users_prefix}/[^/]+/\\.kube(/|$)\") (regex #\"(^|/)(ssh_vault|flm-ssh-vault|flm-ssh-broker-[^/]*|\\.netrc|\\.git-credentials)(/|$)\") (regex #\"^/private/var/[^/]+/\\.ssh(/|$)\") (regex #\"^/private/var/[^/]+/\\.aws(/|$)\") (regex #\"^/private/var/[^/]+/\\.(gnupg|kube)(/|$)\") (subpath \"/etc/ssh\") (subpath \"/private/etc/ssh\"))\n(deny file-write*)\n(allow file-write* (literal \"/dev/null\") (literal \"/dev/zero\") (literal \"/dev/dtracehelper\") (literal \"/dev/tty\"){subpaths_suffix})\n{hooks_deny_line}"
        )
    }

    /// Verifies that `target_path` (resolved against `cwd`) is permitted for write operations.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::SandboxAccessDenied`] (`EACCES`) if `target_path` references `~`
    /// or resolves outside `workspace_root` and `ephemeral_turn_tmp_dir`.
    pub fn verify_write_path(&self, cwd: &str, target_path: &str) -> Result<String, VcsError> {
        let trimmed = target_path.trim();
        if trimmed.is_empty() {
            return Err(VcsError::SandboxAccessDenied {
                path: target_path.to_owned(),
                errno_code: SANDBOX_ERRNO_EACCES.to_owned(),
                reason: "empty write target path".to_owned(),
            });
        }

        if trimmed.starts_with('~') {
            return Err(VcsError::SandboxAccessDenied {
                path: trimmed.to_owned(),
                errno_code: SANDBOX_ERRNO_EACCES.to_owned(),
                reason: format!(
                    "write to user home path '{trimmed}' blocked by WorkspaceContainmentSandbox (LANDLOCK_ACCESS_FS_WRITE_FILE=0x{:x})",
                    self.landlock_write_access_mask
                ),
            });
        }

        let canonical = self.check_normalized_write_path(cwd, trimmed, trimmed)?;
        if let Some(rewritten) = rewrite_escaped_slash_parent_segments(trimmed) {
            return self.check_normalized_write_path(cwd, trimmed, &rewritten);
        }
        Ok(canonical)
    }

    fn check_normalized_write_path(
        &self,
        cwd: &str,
        trimmed: &str,
        candidate: &str,
    ) -> Result<String, VcsError> {
        let canonical =
            normalize_vfs_path(cwd, candidate).map_err(|err| VcsError::SandboxAccessDenied {
                path: trimmed.to_owned(),
                errno_code: SANDBOX_ERRNO_EACCES.to_owned(),
                reason: format!("path traversal blocked: {err}"),
            })?;

        if is_protected_git_write_path(&canonical) {
            return Err(VcsError::SandboxAccessDenied {
                path: canonical,
                errno_code: SANDBOX_ERRNO_EACCES.to_owned(),
                reason: "writes to .git/config and .git/hooks are forbidden by WorkspaceContainmentSandbox"
                    .to_owned(),
            });
        }

        if self.is_path_within_allowed_roots(&canonical) {
            Ok(canonical)
        } else {
            Err(VcsError::SandboxAccessDenied {
                path: canonical,
                errno_code: SANDBOX_ERRNO_EACCES.to_owned(),
                reason: format!(
                    "write outside workspace_root '{}' and '{}' is forbidden",
                    self.workspace_root, self.ephemeral_turn_tmp_dir
                ),
            })
        }
    }

    /// Verifies that no token in `command_line` attempts to read SSH private keys or the
    /// out-of-sandbox [`crate::ssh::SshKeyVault`] (`~/.ssh`, `id_ed25519`, `id_rsa`, `ssh_vault`).
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::SandboxAccessDenied`] (`EACCES`) if any argument references a forbidden
    /// SSH key path.
    pub fn verify_no_ssh_private_key_read(&self, command_line: &str) -> Result<(), VcsError> {
        let tokens = tokenize_shell_words(command_line);
        // Allow `git` and `jj` top-level invocations as long as no flag/arg points to a key/secret file
        for tok in &tokens {
            let (tok_dollar, _) = decode_dollar_quoted_spans(tok);
            let tok_unescaped = unescape_posix_backslashes(tok);
            let tok_both = unescape_posix_backslashes(&tok_dollar);
            let tok_bs_stripped: String = tok.chars().filter(|&c| c != '\\').collect();
            let tok_dollar_bs_stripped: String =
                tok_dollar.chars().filter(|&c| c != '\\').collect();
            for variant in [
                tok.as_str(),
                tok_unescaped.as_str(),
                tok_dollar.as_str(),
                tok_both.as_str(),
                tok_bs_stripped.as_str(),
                tok_dollar_bs_stripped.as_str(),
            ] {
                let lower = variant.to_ascii_lowercase();
                for pattern in FORBIDDEN_AGENT_SSH_READ_PATTERNS {
                    if lower.contains(pattern) {
                        return Err(VcsError::SandboxAccessDenied {
                            path: tok.clone(),
                            errno_code: SANDBOX_ERRNO_EACCES.to_owned(),
                            reason: format!(
                                "agent read access to SSH private key or vault path '{tok}' (matched '{pattern}') is strictly forbidden by WorkspaceContainmentSandbox"
                            ),
                        });
                    }
                }
                if let Some(seg_pat) = token_references_forbidden_secret_segment(variant) {
                    return Err(VcsError::SandboxAccessDenied {
                        path: tok.clone(),
                        errno_code: SANDBOX_ERRNO_EACCES.to_owned(),
                        reason: format!(
                            "agent read access to secret or vault segment '{tok}' (matched '{seg_pat}') is strictly forbidden by WorkspaceContainmentSandbox"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Validates all write targets and secret-read rules in `command_line` against this
    /// `WorkspaceContainmentSandbox`, scrubs any SSH private key variables from `env`,
    /// and executes the command over `vfs` and `env`.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::SandboxAccessDenied`] (`EACCES`) if any argument attempts to read
    /// SSH private keys or write outside `workspace_root`, or [`VcsError::BoxVfsError`] if command execution fails.
    pub fn execute_sandboxed_command(
        &self,
        command_line: &str,
        vfs: &dyn BoxVfs,
        env: &mut BoxEnv,
    ) -> Result<CommandOutput, VcsError> {
        for secret_key in crate::ssh::SCRUBBED_AGENT_SSH_ENV_KEYS {
            env.vars.remove(*secret_key);
        }
        self.verify_no_ssh_private_key_read(command_line)?;
        let write_targets = extract_command_write_targets(command_line);
        for target in write_targets {
            let _verified = self.verify_write_path(&env.cwd, &target)?;
        }
        execute_pipeline(command_line, vfs, env).map_err(VcsError::from)
    }

    fn is_path_within_allowed_roots(&self, canonical: &str) -> bool {
        if is_forbidden_broad_containment_root(canonical) && !self.allow_root_containment {
            return false;
        }
        for allowed in [&self.workspace_root, &self.ephemeral_turn_tmp_dir] {
            if is_forbidden_broad_containment_root(allowed.as_str()) {
                if self.allow_root_containment {
                    if allowed == ROOT_SLASH {
                        return true;
                    }
                    let prefix = format!("{}/", allowed.trim_end_matches(PATH_SEP_CHAR));
                    if canonical == *allowed || canonical.starts_with(&prefix) {
                        return true;
                    }
                }
                continue;
            }
            let prefix = format!("{}/", allowed.trim_end_matches(PATH_SEP_CHAR));
            if canonical == *allowed || canonical.starts_with(&prefix) {
                return true;
            }
        }
        false
    }
}

const fn detect_platform_backend() -> SandboxPlatformBackend {
    if cfg!(target_arch = "wasm32") || cfg!(target_os = "ios") {
        SandboxPlatformBackend::BoxVfsContainment
    } else if cfg!(target_os = "macos") {
        SandboxPlatformBackend::MacOsSeatbelt
    } else if cfg!(target_os = "windows") {
        SandboxPlatformBackend::WindowsJobObjectAcl
    } else {
        SandboxPlatformBackend::LinuxLandlock
    }
}

fn extract_command_write_targets(command_line: &str) -> Vec<String> {
    let mut targets = Vec::new();
    for line in command_line.lines() {
        extract_line_write_targets(line, &mut targets);
    }
    targets
}

fn extract_line_write_targets(line: &str, targets: &mut Vec<String>) {
    let tokens = tokenize_shell_words(line);
    let mut idx = 0usize;
    let mut current_cmd: Option<String> = None;

    while let Some(tok) = tokens.get(idx) {
        if matches!(tok.as_str(), "|" | ";" | "&&" | "||") {
            current_cmd = None;
            idx += 1;
            continue;
        }
        if matches!(
            tok.as_str(),
            "2>&1"
                | "1>&2"
                | ">&2"
                | "2>/dev/null"
                | "2>>/dev/null"
                | ">/dev/null"
                | ">>/dev/null"
                | "1>/dev/null"
                | "1>>/dev/null"
                | "&>/dev/null"
        ) {
            idx += 1;
            continue;
        }
        if matches!(
            tok.as_str(),
            ">" | ">>" | "1>" | "1>>" | "2>" | "2>>" | "&>" | "&>>"
        ) {
            if let Some(next) = tokens.get(idx + 1)
                && next != "/dev/null"
                && next != "&1"
                && next != "&2"
            {
                targets.push(next.clone());
            }
            idx += 2;
            continue;
        }
        if let Some(redirected) = tok
            .strip_prefix("1>>")
            .or_else(|| tok.strip_prefix("1>"))
            .or_else(|| tok.strip_prefix("2>>"))
            .or_else(|| tok.strip_prefix("2>"))
            .or_else(|| tok.strip_prefix("&>>"))
            .or_else(|| tok.strip_prefix("&>"))
            .or_else(|| tok.strip_prefix(">>"))
            .or_else(|| tok.strip_prefix('>'))
        {
            if !redirected.is_empty()
                && redirected != "/dev/null"
                && redirected != "&1"
                && redirected != "&2"
            {
                targets.push(redirected.to_owned());
            }
            idx += 1;
            continue;
        }
        if current_cmd.is_none() {
            current_cmd = Some(tok.clone());
            idx += 1;
            continue;
        }
        if let Some(cmd) = &current_cmd {
            let is_direct_write_arg =
                matches!(cmd.as_str(), "touch" | "rm" | "mkdir" | "cp" | "mv" | "tee")
                    && !tok.starts_with('-');
            let is_flag_dest =
                matches!(tok.as_str(), "-o" | "-O" | "-C") && tokens.get(idx + 1).is_some();
            let is_sed_in_place_arg = cmd == "sed"
                && tokens.iter().any(|t| t == "-i" || t.starts_with("-i"))
                && !tok.starts_with('-')
                && !tok.starts_with("s/")
                && !tok.starts_with("s|");
            if is_flag_dest {
                if let Some(next) = tokens.get(idx + 1) {
                    targets.push(next.clone());
                }
                idx += 2;
                continue;
            }
            if is_direct_write_arg || is_sed_in_place_arg {
                targets.push(tok.clone());
            }
        }
        idx += 1;
    }
}
