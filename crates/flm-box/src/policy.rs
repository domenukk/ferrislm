//! Multi-tier command safety policy (`CommandSafetyPolicy`) and approval broker (`UserApprovalBroker`).

use std::{collections::BTreeSet, fmt, sync::RwLock};

use serde::{Deserialize, Serialize};

pub use crate::{
    policy_helpers::{
        decode_dollar_quoted_spans, rewrite_escaped_slash_parent_segments,
        unescape_posix_backslashes,
    },
    policy_tokens::tokenize_shell_words,
};
use crate::{
    policy_tokens::{looks_like_path_argument, parse_fd_exec_batches, split_pipeline_and_chains},
    vfs::{BoxError, DEFAULT_ROOT_PATH, PATH_SEP_CHAR, ROOT_SLASH, normalize_vfs_path},
};

/// Sensitive path patterns that are unconditionally blocked (`HardDeny`).
pub const SENSITIVE_PATH_PATTERNS: &[&str] = &[
    "~/.ssh",
    "/.ssh",
    "ssh_vault",
    "flm-ssh-vault",
    "flm-ssh-broker-",
    "sshkey-",
    "id_ed25519",
    "id_rsa",
    "id_ecdsa",
    "~/.aws",
    "/.aws",
    "~/.gnupg",
    "/.gnupg",
    "~/.kube",
    "/.kube",
    "/etc/shadow",
    "/etc/sudoers",
    "/etc/passwd",
    ".netrc",
    ".npmrc",
    ".git-credentials",
    ".git/hooks",
    ".git/config",
];

/// Sensitive dotenv filenames blocked from automated command inspection or mutation.
pub const SENSITIVE_DOTENV_NAMES: &[&str] =
    &[".env", ".env.local", ".env.production", ".env.secret"];

/// Destructive command substrings that are unconditionally classified as [`CommandSafetyTier::HardDeny`].
pub const DESTRUCTIVE_COMMAND_PATTERNS: &[&str] = &[
    "rm -rf /",
    "rm -fr /",
    "mkfs",
    "dd if=",
    ":(){:|:&};:",
    "chmod -R 777 /",
];

/// Privilege-escalation utilities that are unconditionally classified as [`CommandSafetyTier::HardDeny`].
pub const PRIVILEGE_ESCALATION_BINARIES: &[&str] = &["sudo", "su", "doas", "chroot", "nsenter"];

/// Read-only POSIX applets eligible for [`CommandSafetyTier::AutoAllow`] when not redirecting output.
pub const READ_ONLY_APPLETS: &[&str] = &[
    "awk",
    "base64",
    "basename",
    "cat",
    "cd",
    "cut",
    "date",
    "diff",
    "dirname",
    "du",
    "echo",
    "export",
    "false",
    "fd",
    "fdfind",
    "find",
    "grep",
    "head",
    "hexdump",
    "id",
    "jq",
    "ls",
    "printenv",
    "pwd",
    "realpath",
    "rg",
    "sed",
    "seq",
    "sha256sum",
    "shasum",
    "sort",
    "stat",
    "tail",
    "test",
    "tr",
    "tree",
    "true",
    "uname",
    "uniq",
    "wc",
    "which",
    "whoami",
    "xxd",
    "[",
    "[[",
    "unset",
    "local",
    "declare",
    "typeset",
    "readonly",
    "read",
    "shift",
    "break",
    "continue",
    "return",
    "exit",
    ":",
];

/// Mutating POSIX applets requiring [`CommandSafetyTier::AskUserApproval`] inside workspace roots.
pub const MUTATING_APPLETS: &[&str] = &[
    "cargo",
    "chmod",
    "clippy",
    "cp",
    "curl",
    "eval",
    "ln",
    "mkdir",
    "mktemp",
    "mv",
    "nc",
    "netcat",
    "patch",
    "python",
    "python3",
    "rm",
    "rmdir",
    "rustc",
    "rustfmt",
    "source",
    ".",
    crate::ssh_cli::APPLET_SSH,
    crate::ssh_cli::APPLET_SSH_KEYGEN,
    "tar",
    "tee",
    "touch",
    "wget",
];

/// Three-tier governance classification for agent shell and applet commands (`L50.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CommandSafetyTier {
    /// Safe read-only inspection inside [`AllowedWorkspaceRoots`]; executes immediately without modal prompt.
    AutoAllow,
    /// Mutates files or network resources inside [`AllowedWorkspaceRoots`]; suspends on [`UserApprovalBroker`].
    AskUserApproval,
    /// Attempts path escape (`..`, `~/.ssh`, `~/.aws`, `.env`) or destructive operation; rejected unconditionally.
    HardDeny,
}

/// Interactive user decision emitted by [`CommandApprovalCard`] in the Studio UI or CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CommandApprovalDecision {
    /// Execute this specific command invocation once (`[Allow Once]`).
    AllowOnce,
    /// Execute this command and remember approval for the remainder of the session (`[Allow Session]`).
    AllowSession,
    /// Reject the command and return [`BoxError::ApprovalDenied`] (`[Deny]`).
    Deny,
}

impl CommandApprovalDecision {
    /// Returns the canonical button label rendered in `CommandApprovalCard`.
    #[must_use]
    pub const fn button_label(self) -> &'static str {
        match self {
            Self::AllowOnce => "[Allow Once]",
            Self::AllowSession => "[Allow Session]",
            Self::Deny => "[Deny]",
        }
    }
}

/// Interactive UI descriptor rendered when [`CommandSafetyTier::AskUserApproval`] suspends on [`UserApprovalBroker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandApprovalCard {
    /// Full command line or pipeline requiring user confirmation.
    pub command_line: String,
    /// Classified safety tier (`AskUserApproval`).
    pub tier: CommandSafetyTier,
    /// Human-readable explanation of why approval is required.
    pub reason: String,
    /// Canonical workspace paths affected by the mutation.
    pub affected_paths: Vec<String>,
    /// Interactive action buttons (`[Allow Once]`, `[Allow Session]`, `[Deny]`).
    pub available_decisions: Vec<CommandApprovalDecision>,
}

/// Result of evaluating a command line against [`CommandSafetyPolicy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandEvaluation {
    /// Assigned safety tier (`AutoAllow`, `AskUserApproval`, or `HardDeny`).
    pub tier: CommandSafetyTier,
    /// Diagnostic explanation of the classification.
    pub reason: String,
    /// Canonical paths referenced by the command.
    pub referenced_paths: Vec<String>,
    /// Populated when `tier == CommandSafetyTier::AskUserApproval`.
    pub approval_card: Option<CommandApprovalCard>,
}

/// Canonical workspace root allowlist enforcing path containment and sensitive dotfile blocking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllowedWorkspaceRoots {
    roots: Vec<String>,
    #[serde(default)]
    allow_root_containment: bool,
}

impl Default for AllowedWorkspaceRoots {
    fn default() -> Self {
        Self::new(vec![DEFAULT_ROOT_PATH.to_owned()])
    }
}

impl AllowedWorkspaceRoots {
    /// Creates an `AllowedWorkspaceRoots` policy from one or more canonical workspace directories.
    #[must_use]
    pub fn new(raw_roots: Vec<String>) -> Self {
        let mut roots = Vec::new();
        for raw in raw_roots {
            let norm = match normalize_vfs_path(ROOT_SLASH, &raw) {
                Ok(path) => path,
                Err(err) => {
                    tracing::debug!(
                        "flm-box policy: failed to normalize writable root '{raw}': {err}"
                    );
                    DEFAULT_ROOT_PATH.to_owned()
                }
            };
            if !roots.contains(&norm) {
                roots.push(norm);
            }
        }
        if roots.is_empty() {
            roots.push(DEFAULT_ROOT_PATH.to_owned());
        }
        Self {
            roots,
            allow_root_containment: false,
        }
    }

    /// Explicitly configures whether `/` (`ROOT_SLASH`) is permitted as a containment root.
    #[must_use]
    pub const fn with_allow_root_containment(mut self, allow: bool) -> Self {
        self.allow_root_containment = allow;
        self
    }

    /// Returns the slice of allowed canonical root directories.
    #[must_use]
    pub fn roots(&self) -> &[String] {
        &self.roots
    }

    /// Validates that `raw_path` (resolved relative to `cwd`) does not touch sensitive paths
    /// (`~/.ssh`, `~/.aws`, `.env`) or escape outside `self.roots`.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError::SafetyPolicyViolation`] if `raw_path` escapes the workspace or targets a sensitive file.
    pub fn validate_path(&self, cwd: &str, raw_path: &str) -> Result<String, BoxError> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return Err(BoxError::SafetyPolicyViolation {
                command: raw_path.to_owned(),
                reason: "empty path argument".to_owned(),
            });
        }

        let unescaped = unescape_posix_backslashes(trimmed);
        if trimmed.starts_with('~') || unescaped.starts_with('~') {
            return Err(BoxError::SafetyPolicyViolation {
                command: trimmed.to_owned(),
                reason: "home directory expansion ('~') outside workspace root is forbidden"
                    .to_owned(),
            });
        }

        if let Some(sensitive) = crate::policy_helpers::matches_sensitive_token(trimmed) {
            return Err(BoxError::SafetyPolicyViolation {
                command: trimmed.to_owned(),
                reason: format!("access to sensitive path '{sensitive}' is HardDeny"),
            });
        }

        let canonical = self.check_normalized_path(cwd, trimmed, &unescaped)?;
        if let Some(rewritten) = rewrite_escaped_slash_parent_segments(&unescaped) {
            return self.check_normalized_path(cwd, trimmed, &rewritten);
        }
        Ok(canonical)
    }

    fn check_normalized_path(
        &self,
        cwd: &str,
        trimmed: &str,
        candidate: &str,
    ) -> Result<String, BoxError> {
        let canonical =
            normalize_vfs_path(cwd, candidate).map_err(|err| BoxError::SafetyPolicyViolation {
                command: trimmed.to_owned(),
                reason: format!("path traversal blocked: {err}"),
            })?;
        if let Some(sensitive) = crate::policy_helpers::matches_sensitive_token(&canonical) {
            return Err(BoxError::SafetyPolicyViolation {
                command: trimmed.to_owned(),
                reason: format!("access to sensitive path '{sensitive}' is HardDeny"),
            });
        }
        if canonical == ROOT_SLASH && !self.allow_root_containment {
            return Err(BoxError::SafetyPolicyViolation {
                command: trimmed.to_owned(),
                reason:
                    "root path ('/') is rejected unless explicitly configured for root containment"
                        .to_owned(),
            });
        }
        let inside_any_root = self.roots.iter().any(|root| {
            if root == ROOT_SLASH {
                self.allow_root_containment
            } else {
                canonical == *root
                    || canonical.starts_with(&format!("{}/", root.trim_end_matches(PATH_SEP_CHAR)))
            }
        });
        if !inside_any_root {
            return Err(BoxError::SafetyPolicyViolation {
                command: trimmed.to_owned(),
                reason: format!(
                    "resolved path '{canonical}' escapes AllowedWorkspaceRoots {:?}",
                    self.roots
                ),
            });
        }
        Ok(canonical)
    }
}

/// Broker interface that suspends [`CommandSafetyTier::AskUserApproval`] commands and returns
/// the user's interactive [`CommandApprovalDecision`].
pub trait UserApprovalBroker: Send + Sync + fmt::Debug {
    /// Prompts the user (or headless test policy) with `card` and awaits a [`CommandApprovalDecision`].
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] if the broker channel fails.
    fn request_approval(
        &self,
        card: &CommandApprovalCard,
    ) -> Result<CommandApprovalDecision, BoxError>;
}

/// Deterministic [`UserApprovalBroker`] implementation for unit, widget, and integration tests.
#[derive(Debug)]
pub struct AutomatedApprovalBroker {
    decision: CommandApprovalDecision,
    recorded_cards: RwLock<Vec<CommandApprovalCard>>,
}

impl AutomatedApprovalBroker {
    /// Creates an `AutomatedApprovalBroker` that responds to every prompt with `decision`.
    #[must_use]
    pub const fn new(decision: CommandApprovalDecision) -> Self {
        Self {
            decision,
            recorded_cards: RwLock::new(Vec::new()),
        }
    }

    /// Returns a snapshot of all [`CommandApprovalCard`] prompts presented to this broker.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError::IoError`] if the internal lock is poisoned.
    pub fn recorded_cards(&self) -> Result<Vec<CommandApprovalCard>, BoxError> {
        let cards = self
            .recorded_cards
            .read()
            .map_err(|err| BoxError::IoError {
                path: "AutomatedApprovalBroker".to_owned(),
                detail: format!("lock poisoned: {err}"),
            })?
            .clone();
        Ok(cards)
    }
}

impl UserApprovalBroker for AutomatedApprovalBroker {
    fn request_approval(
        &self,
        card: &CommandApprovalCard,
    ) -> Result<CommandApprovalDecision, BoxError> {
        self.recorded_cards
            .write()
            .map_err(|err| BoxError::IoError {
                path: card.command_line.clone(),
                detail: format!("lock poisoned: {err}"),
            })?
            .push(card.clone());
        Ok(self.decision)
    }
}

/// Multi-tier command safety policy (`L50.2`) combining [`AllowedWorkspaceRoots`] path sandboxing
/// with 3-tier command governance (`AutoAllow`, `AskUserApproval`, `HardDeny`).
#[derive(Debug)]
pub struct CommandSafetyPolicy {
    allowed_roots: AllowedWorkspaceRoots,
    session_approved_commands: RwLock<BTreeSet<String>>,
}

impl Default for CommandSafetyPolicy {
    fn default() -> Self {
        Self::new(AllowedWorkspaceRoots::default())
    }
}

impl CommandSafetyPolicy {
    /// Creates a new `CommandSafetyPolicy` enforcing `allowed_roots`.
    #[must_use]
    pub const fn new(allowed_roots: AllowedWorkspaceRoots) -> Self {
        Self {
            allowed_roots,
            session_approved_commands: RwLock::new(BTreeSet::new()),
        }
    }

    /// Returns a reference to the underlying [`AllowedWorkspaceRoots`].
    #[must_use]
    pub const fn allowed_roots(&self) -> &AllowedWorkspaceRoots {
        &self.allowed_roots
    }

    /// Classifies `command_line` executed from `cwd` into `AutoAllow`, `AskUserApproval`, or `HardDeny`.
    #[must_use]
    pub fn classify_command(&self, cwd: &str, command_line: &str) -> CommandEvaluation {
        let trimmed = command_line.trim();
        if trimmed.is_empty() {
            return CommandEvaluation {
                tier: CommandSafetyTier::HardDeny,
                reason: "empty command line".to_owned(),
                referenced_paths: Vec::new(),
                approval_card: None,
            };
        }

        for pattern in DESTRUCTIVE_COMMAND_PATTERNS {
            if trimmed.contains(pattern) {
                return CommandEvaluation {
                    tier: CommandSafetyTier::HardDeny,
                    reason: format!("destructive command pattern '{pattern}' is forbidden"),
                    referenced_paths: Vec::new(),
                    approval_card: None,
                };
            }
        }

        let (stages, has_unclosed_quote) = split_pipeline_and_chains(trimmed);
        let mut referenced_paths: Vec<String> = Vec::new();
        let mut requires_approval = false;
        let mut approval_reasons: Vec<String> = Vec::new();
        if has_unclosed_quote {
            requires_approval = true;
            approval_reasons.push("unclosed quote in command line".to_owned());
        }

        let mut running_cwd = cwd.to_owned();
        for stage in stages {
            let eval_step =
                self.evaluate_single_stage(&mut running_cwd, &stage, &mut referenced_paths);
            match eval_step {
                StageVerdict::HardDeny(reason) => {
                    return CommandEvaluation {
                        tier: CommandSafetyTier::HardDeny,
                        reason,
                        referenced_paths,
                        approval_card: None,
                    };
                }
                StageVerdict::AskApproval(reason) => {
                    requires_approval = true;
                    approval_reasons.push(reason);
                }
                StageVerdict::AutoAllow => {}
            }
        }

        let (substitutions, has_unclosed_sub, has_process_sub) =
            crate::policy_helpers::extract_command_substitutions(trimmed);
        if has_unclosed_sub {
            requires_approval = true;
            approval_reasons.push("unclosed command substitution".to_owned());
        }
        if has_process_sub {
            requires_approval = true;
            approval_reasons.push("process substitution requires approval".to_owned());
        }
        for sub_cmd in substitutions {
            let sub_eval = self.classify_command(&running_cwd, &sub_cmd);
            for p in sub_eval.referenced_paths {
                if !referenced_paths.contains(&p) {
                    referenced_paths.push(p);
                }
            }
            match sub_eval.tier {
                CommandSafetyTier::HardDeny => {
                    return CommandEvaluation {
                        tier: CommandSafetyTier::HardDeny,
                        reason: sub_eval.reason,
                        referenced_paths,
                        approval_card: None,
                    };
                }
                CommandSafetyTier::AskUserApproval => {
                    requires_approval = true;
                    approval_reasons.push(sub_eval.reason);
                }
                CommandSafetyTier::AutoAllow => {}
            }
        }

        if requires_approval {
            let reason = approval_reasons.join("; ");
            let card = CommandApprovalCard {
                command_line: trimmed.to_owned(),
                tier: CommandSafetyTier::AskUserApproval,
                reason: reason.clone(),
                affected_paths: referenced_paths.clone(),
                available_decisions: vec![
                    CommandApprovalDecision::AllowOnce,
                    CommandApprovalDecision::AllowSession,
                    CommandApprovalDecision::Deny,
                ],
            };
            CommandEvaluation {
                tier: CommandSafetyTier::AskUserApproval,
                reason,
                referenced_paths,
                approval_card: Some(card),
            }
        } else {
            CommandEvaluation {
                tier: CommandSafetyTier::AutoAllow,
                reason: "read-only command inside allowed workspace roots".to_owned(),
                referenced_paths,
                approval_card: None,
            }
        }
    }

    /// Evaluates `command_line` and, if classified as [`CommandSafetyTier::AskUserApproval`],
    /// consults the session approval cache or suspends on `broker`.
    ///
    /// # Errors
    ///
    /// Returns [`BoxError::SafetyPolicyViolation`] for `HardDeny` commands or
    /// [`BoxError::ApprovalDenied`] if the user selects `[Deny]`.
    pub fn authorize_command(
        &self,
        cwd: &str,
        command_line: &str,
        broker: &dyn UserApprovalBroker,
    ) -> Result<CommandSafetyTier, BoxError> {
        let eval = self.classify_command(cwd, command_line);
        match eval.tier {
            CommandSafetyTier::HardDeny => Err(BoxError::SafetyPolicyViolation {
                command: command_line.to_owned(),
                reason: eval.reason,
            }),
            CommandSafetyTier::AutoAllow => Ok(CommandSafetyTier::AutoAllow),
            CommandSafetyTier::AskUserApproval => {
                let is_cached = self
                    .session_approved_commands
                    .read()
                    .map_err(|err| BoxError::IoError {
                        path: command_line.to_owned(),
                        detail: format!("session approval lock poisoned: {err}"),
                    })?
                    .contains(command_line.trim());
                if is_cached {
                    return Ok(CommandSafetyTier::AskUserApproval);
                }
                let card = eval.approval_card.ok_or_else(|| BoxError::IoError {
                    path: command_line.to_owned(),
                    detail: "missing approval card for AskUserApproval command".to_owned(),
                })?;
                let decision = broker.request_approval(&card)?;
                match decision {
                    CommandApprovalDecision::AllowOnce => Ok(CommandSafetyTier::AskUserApproval),
                    CommandApprovalDecision::AllowSession => {
                        let _inserted = self
                            .session_approved_commands
                            .write()
                            .map_err(|err| BoxError::IoError {
                                path: command_line.to_owned(),
                                detail: format!("session approval lock poisoned: {err}"),
                            })?
                            .insert(command_line.trim().to_owned());
                        Ok(CommandSafetyTier::AskUserApproval)
                    }
                    CommandApprovalDecision::Deny => Err(BoxError::ApprovalDenied {
                        command: command_line.to_owned(),
                    }),
                }
            }
        }
    }

    fn inspect_stage_redirect(
        &self,
        cwd: &str,
        tokens: &[crate::policy_helpers::DetailedShellWord],
        idx: usize,
        referenced_paths: &mut Vec<String>,
    ) -> Result<Option<(usize, bool)>, String> {
        crate::policy_tokens::inspect_stage_redirect_token(
            &self.allowed_roots,
            cwd,
            tokens,
            idx,
            referenced_paths,
        )
    }

    fn evaluate_xargs_stage(
        &self,
        cwd: &mut String,
        tokens: &[crate::policy_helpers::DetailedShellWord],
        referenced_paths: &mut Vec<String>,
    ) -> StageVerdict {
        let mut sub_idx = 1usize;
        let mut extra_sub_indices = Vec::new();
        while sub_idx < tokens.len() {
            match crate::policy_tokens::step_xargs_option(
                cwd,
                &self.allowed_roots,
                tokens,
                sub_idx,
                referenced_paths,
            ) {
                Ok(crate::policy_tokens::XargsOptionStep::EndOfOptions { advance }) => {
                    sub_idx += advance;
                    break;
                }
                Ok(crate::policy_tokens::XargsOptionStep::Advance {
                    advance,
                    also_check_from_next,
                }) => {
                    if also_check_from_next {
                        extra_sub_indices.push(sub_idx + 1);
                    }
                    sub_idx += advance;
                }
                Err(reason) => return StageVerdict::HardDeny(reason),
            }
        }
        extra_sub_indices.push(sub_idx);
        for start in extra_sub_indices {
            let sub_tokens = tokens.get(start..).unwrap_or(&[]);
            if sub_tokens.is_empty() {
                continue;
            }
            let sub_stage = sub_tokens
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            if let StageVerdict::HardDeny(reason) =
                self.evaluate_single_stage(cwd, &sub_stage, referenced_paths)
            {
                return StageVerdict::HardDeny(reason);
            }
            let sub_eval = self.classify_command(cwd, &sub_stage);
            for p in sub_eval.referenced_paths {
                if !referenced_paths.contains(&p) {
                    referenced_paths.push(p);
                }
            }
            if sub_eval.tier == CommandSafetyTier::HardDeny {
                return StageVerdict::HardDeny(sub_eval.reason);
            }
        }
        StageVerdict::AskApproval(
            "xargs dynamic stdin argument execution requires approval".to_owned(),
        )
    }

    fn evaluate_outer_group_stage(
        &self,
        cwd: &str,
        stage: &str,
        referenced_paths: &mut Vec<String>,
    ) -> Option<StageVerdict> {
        let (inner_group, trailing) = crate::policy_tokens::split_outer_group_with_trailing(stage)?;
        let mut trailing_out_redir = false;
        if !trailing.is_empty() {
            let trail_tokens = crate::policy_helpers::tokenize_shell_words_detailed(trailing);
            let mut t_idx = 0usize;
            while t_idx < trail_tokens.len() {
                match self.inspect_stage_redirect(cwd, &trail_tokens, t_idx, referenced_paths) {
                    Ok(Some((step, redirected))) => {
                        trailing_out_redir |= redirected;
                        t_idx += step;
                    }
                    Ok(None) => return None,
                    Err(reason) => return Some(StageVerdict::HardDeny(reason)),
                }
            }
        }
        if inner_group.is_empty() {
            return Some(if trailing_out_redir {
                StageVerdict::AskApproval("file/process redirection requires approval".to_owned())
            } else {
                StageVerdict::AutoAllow
            });
        }
        let sub_eval = self.classify_command(cwd, inner_group);
        for p in sub_eval.referenced_paths {
            if !referenced_paths.contains(&p) {
                referenced_paths.push(p);
            }
        }
        Some(match sub_eval.tier {
            CommandSafetyTier::HardDeny => StageVerdict::HardDeny(sub_eval.reason),
            CommandSafetyTier::AskUserApproval => StageVerdict::AskApproval(sub_eval.reason),
            CommandSafetyTier::AutoAllow if trailing_out_redir => {
                StageVerdict::AskApproval("file/process redirection requires approval".to_owned())
            }
            CommandSafetyTier::AutoAllow => StageVerdict::AutoAllow,
        })
    }

    fn evaluate_single_stage(
        &self,
        cwd: &mut String,
        stage: &str,
        referenced_paths: &mut Vec<String>,
    ) -> StageVerdict {
        if let Some(group_verdict) = self.evaluate_outer_group_stage(cwd, stage, referenced_paths) {
            return group_verdict;
        }

        let (has_var_expansion, has_sensitive_var) =
            crate::policy_helpers::inspect_unquoted_variable_expansion(stage);
        if has_sensitive_var {
            return StageVerdict::HardDeny(
                "variable or ANSI-C expansion references sensitive path".to_owned(),
            );
        }

        let raw_tokens = crate::policy_helpers::tokenize_shell_words_detailed(stage);
        let mut start_idx = 0usize;
        while let Some(tok) = raw_tokens.get(start_idx) {
            if matches!(
                tok.text.as_str(),
                "if" | "then" | "elif" | "else" | "do" | "while" | "until" | "!"
            ) {
                start_idx += 1;
            } else {
                break;
            }
        }
        let kw_stripped = raw_tokens.get(start_idx..).unwrap_or(&[]);
        if let Some(first_kw_w) = kw_stripped.first() {
            let first_kw = first_kw_w.text.as_str();
            if matches!(first_kw, "fi" | "done" | "esac") && kw_stripped.len() == 1 {
                return StageVerdict::AutoAllow;
            }
            if matches!(
                first_kw,
                "fi" | "done" | "esac" | "{" | "}" | "for" | "case" | "set"
            ) {
                if let Some(deny) =
                    scan_compound_words_for_hard_deny(&self.allowed_roots, cwd, kw_stripped)
                {
                    return deny;
                }
                return StageVerdict::AskApproval(format!(
                    "shell control construct '{first_kw}' requires approval"
                ));
            }
        }

        let unwrapped = match crate::policy_helpers::unwrap_stage_wrappers(
            kw_stripped,
            cwd,
            &self.allowed_roots,
        ) {
            Ok(u) if u.is_pure_lookup_or_assignment => {
                *cwd = u.effective_cwd;
                if let Some(env_reason) = u.dangerous_env_approval_reason {
                    return StageVerdict::AskApproval(env_reason);
                }
                return if has_var_expansion {
                    StageVerdict::AskApproval(
                        "shell variable expansion requires approval".to_owned(),
                    )
                } else {
                    StageVerdict::AutoAllow
                };
            }
            Ok(u) => u,
            Err(reason) => return StageVerdict::HardDeny(reason),
        };
        let mut effective_cwd = unwrapped.effective_cwd;
        let dangerous_env_reason = unwrapped.dangerous_env_approval_reason;
        let env_split_payload = unwrapped.env_split_string_payload;
        let tokens = unwrapped.tokens;

        // Strip any leading redirects (`<.env cat`) before extracting `cmd_name` while validating every redirect.
        let mut has_output_redirect = false;
        let mut non_redirect_words: Vec<crate::policy_helpers::DetailedShellWord> = Vec::new();
        let mut r_idx = 0usize;
        while r_idx < tokens.len() {
            match self.inspect_stage_redirect(&effective_cwd, tokens, r_idx, referenced_paths) {
                Ok(Some((step, redirected))) => {
                    has_output_redirect |= redirected;
                    r_idx += step;
                }
                Ok(None) => {
                    if let Some(w) = tokens.get(r_idx) {
                        non_redirect_words.push(w.clone());
                    }
                    r_idx += 1;
                }
                Err(reason) => return StageVerdict::HardDeny(reason),
            }
        }

        if let Some(ref split_payload) = env_split_payload {
            *cwd = effective_cwd.clone();
            return self.evaluate_env_split_stage(
                &effective_cwd,
                stage.len(),
                split_payload,
                dangerous_env_reason,
                referenced_paths,
            );
        }

        if non_redirect_words.iter().any(|w| w.has_unquoted_meta) {
            if let Some(deny) = scan_compound_words_for_hard_deny(
                &self.allowed_roots,
                &effective_cwd,
                &non_redirect_words,
            ) {
                return deny;
            }
            *cwd = effective_cwd;
            return StageVerdict::AskApproval(
                "residual shell compound/operator token requires approval".to_owned(),
            );
        }

        let Some(cmd_word) = non_redirect_words.first() else {
            *cwd = effective_cwd;
            return if has_output_redirect {
                StageVerdict::AskApproval("shell redirection requires approval".to_owned())
            } else {
                StageVerdict::AutoAllow
            };
        };
        let cmd_name = cmd_word.text.clone();

        if PRIVILEGE_ESCALATION_BINARIES.contains(&cmd_name.as_str()) {
            return StageVerdict::HardDeny(format!(
                "privilege escalation command '{cmd_name}' is HardDeny"
            ));
        }

        let (non_redirect_args, has_unquoted_glob) = match self.inspect_stage_arguments(
            &cmd_name,
            &non_redirect_words,
            &mut effective_cwd,
            referenced_paths,
        ) {
            Ok(pair) => pair,
            Err(reason) => return StageVerdict::HardDeny(reason),
        };

        *cwd = effective_cwd;

        if cmd_name == "xargs" {
            return self.evaluate_xargs_stage(cwd, &non_redirect_words, referenced_paths);
        }
        if matches!(cmd_name.as_str(), "fd" | "fdfind")
            && let Some(verdict) =
                self.evaluate_fd_exec_stage(cwd, &non_redirect_words, referenced_paths)
        {
            return verdict;
        }
        if let Some(env_reason) = dangerous_env_reason {
            return StageVerdict::AskApproval(env_reason);
        }
        if let Some(escalation) =
            crate::policy_helpers::check_read_only_applet_escalation(&cmd_name, &non_redirect_args)
        {
            return StageVerdict::AskApproval(escalation);
        }
        if has_output_redirect {
            return StageVerdict::AskApproval(
                "file/process redirection requires approval".to_owned(),
            );
        }
        if has_unquoted_glob {
            return StageVerdict::AskApproval(
                "unquoted shell glob expansion requires approval".to_owned(),
            );
        }
        if MUTATING_APPLETS.contains(&cmd_name.as_str()) {
            return StageVerdict::AskApproval(format!("workspace mutation command '{cmd_name}'"));
        }
        if matches!(
            cmd_name.as_str(),
            crate::ssh_cli::APPLET_GIT | crate::ssh_cli::APPLET_JJ | crate::ssh_cli::APPLET_SSH_ADD
        ) {
            if !has_var_expansion
                && crate::policy_helpers::is_read_only_vcs_or_ssh_invocation(
                    &cmd_name,
                    &non_redirect_args,
                )
            {
                return StageVerdict::AutoAllow;
            }
            return StageVerdict::AskApproval(format!("VCS/SSH mutation command '{cmd_name}'"));
        }
        if READ_ONLY_APPLETS.contains(&cmd_name.as_str())
            || crate::applets_agent::AGENT_EXTRA_APPLETS.contains(&cmd_name.as_str())
        {
            if has_var_expansion {
                return StageVerdict::AskApproval(
                    "shell variable expansion requires approval".to_owned(),
                );
            }
            return StageVerdict::AutoAllow;
        }

        StageVerdict::AskApproval(format!("unclassified external command '{cmd_name}'"))
    }

    fn evaluate_env_split_stage(
        &self,
        effective_cwd: &str,
        outer_stage_len: usize,
        split_payload: &str,
        dangerous_env_reason: Option<String>,
        referenced_paths: &mut Vec<String>,
    ) -> StageVerdict {
        let trimmed_split = split_payload.trim();
        if !trimmed_split.is_empty() {
            let sub_eval = self.classify_command(effective_cwd, trimmed_split);
            for p in sub_eval.referenced_paths {
                if !referenced_paths.contains(&p) {
                    referenced_paths.push(p);
                }
            }
            if sub_eval.tier == CommandSafetyTier::HardDeny {
                return StageVerdict::HardDeny(sub_eval.reason);
            }
            if trimmed_split.starts_with('-') && trimmed_split.len() < outer_stage_len {
                let env_re_eval =
                    self.classify_command(effective_cwd, &format!("env {trimmed_split}"));
                for p in env_re_eval.referenced_paths {
                    if !referenced_paths.contains(&p) {
                        referenced_paths.push(p);
                    }
                }
                if env_re_eval.tier == CommandSafetyTier::HardDeny {
                    return StageVerdict::HardDeny(env_re_eval.reason);
                }
            }
        }
        StageVerdict::AskApproval(
            dangerous_env_reason
                .unwrap_or_else(|| "env -S/--split-string requires approval".to_owned()),
        )
    }

    fn evaluate_fd_exec_stage(
        &self,
        cwd: &mut String,
        non_redirect_words: &[crate::policy_helpers::DetailedShellWord],
        referenced_paths: &mut Vec<String>,
    ) -> Option<StageVerdict> {
        let (batches, _) = parse_fd_exec_batches(non_redirect_words);
        let batches = batches?;
        for sub_stage in batches {
            let trimmed_sub = sub_stage.trim();
            if trimmed_sub.is_empty() {
                continue;
            }
            if let StageVerdict::HardDeny(reason) =
                self.evaluate_single_stage(cwd, trimmed_sub, referenced_paths)
            {
                return Some(StageVerdict::HardDeny(reason));
            }
            let sub_eval = self.classify_command(cwd, trimmed_sub);
            for p in sub_eval.referenced_paths {
                if !referenced_paths.contains(&p) {
                    referenced_paths.push(p);
                }
            }
            if sub_eval.tier == CommandSafetyTier::HardDeny {
                return Some(StageVerdict::HardDeny(sub_eval.reason));
            }
        }
        Some(StageVerdict::AskApproval(
            "fd '-x'/'--exec' command execution requires approval".to_owned(),
        ))
    }

    fn inspect_stage_arguments(
        &self,
        cmd_name: &str,
        non_redirect_words: &[crate::policy_helpers::DetailedShellWord],
        effective_cwd: &mut String,
        referenced_paths: &mut Vec<String>,
    ) -> Result<(Vec<String>, bool), String> {
        let fd_exec_mask = if matches!(cmd_name, "fd" | "fdfind") {
            Some(parse_fd_exec_batches(non_redirect_words).1)
        } else {
            None
        };
        let mut has_unquoted_glob = false;
        let mut non_redirect_args = Vec::new();
        let mut idx = 1usize;

        while let Some(tok_w) = non_redirect_words.get(idx) {
            if fd_exec_mask
                .as_ref()
                .is_some_and(|mask| mask.get(idx).copied() == Some(true))
            {
                non_redirect_args.push(tok_w.text.clone());
                idx += 1;
                continue;
            }
            let tok = tok_w.text.as_str();
            non_redirect_args.push(tok.to_owned());

            let extra_consumed = crate::policy_helpers::validate_flag_attached_or_paired_path(
                cmd_name,
                non_redirect_words,
                idx,
                effective_cwd,
                &self.allowed_roots,
                referenced_paths,
            )?;
            if extra_consumed > 0 {
                for extra_i in 1..=extra_consumed {
                    if let Some(next_w) = non_redirect_words.get(idx + extra_i) {
                        non_redirect_args.push(next_w.text.clone());
                        if next_w.has_unquoted_glob {
                            has_unquoted_glob = true;
                        }
                    }
                }
                idx += 1 + extra_consumed;
                continue;
            }

            if tok_w.has_unquoted_glob
                && !((cmd_name == "[" || cmd_name == "[[") && (tok == "]" || tok == "]]"))
            {
                has_unquoted_glob = true;
            }

            if cmd_name == "find" && crate::applets_fs::FORBIDDEN_FIND_FLAGS.contains(&tok) {
                return Err(format!(
                    "find flag '{tok}' is HardDeny (command execution / deletion via find is blocked)"
                ));
            }

            let prev_arg = idx.checked_sub(1).and_then(|p| {
                if p == 0 {
                    None
                } else {
                    non_redirect_words.get(p).map(|w| w.text.as_str())
                }
            });
            let is_pattern_value = matches!(
                prev_arg,
                Some(
                    "-name"
                        | "-iname"
                        | "-path"
                        | "-wholename"
                        | "-g"
                        | "--glob"
                        | "--iglob"
                        | "-e"
                )
            );
            if !is_pattern_value && looks_like_path_argument(cmd_name, tok, idx) {
                let canon = self
                    .allowed_roots
                    .validate_path(effective_cwd, tok)
                    .map_err(|err| err.to_string())?;
                if cmd_name == "cd" {
                    effective_cwd.clone_from(&canon);
                }
                referenced_paths.push(canon);
            }
            if let Some(ref raw_win) = tok_w.raw_unquoted_backslashes {
                if let Some(pat) = crate::policy_helpers::matches_sensitive_token(raw_win) {
                    return Err(format!("access to sensitive path '{pat}' is HardDeny"));
                }
                if !is_pattern_value
                    && !tok.starts_with('-')
                    && (!raw_win.starts_with('\\') || raw_win.starts_with("\\\\"))
                    && looks_like_path_argument(cmd_name, raw_win, idx)
                {
                    let win_canon = self
                        .allowed_roots
                        .validate_path(effective_cwd, raw_win)
                        .map_err(|err| err.to_string())?;
                    if !referenced_paths.contains(&win_canon) {
                        referenced_paths.push(win_canon);
                    }
                }
            }
            idx += 1;
        }
        Ok((non_redirect_args, has_unquoted_glob))
    }
}

enum StageVerdict {
    AutoAllow,
    AskApproval(String),
    HardDeny(String),
}

fn scan_compound_words_for_hard_deny(
    allowed_roots: &AllowedWorkspaceRoots,
    cwd: &str,
    words: &[crate::policy_helpers::DetailedShellWord],
) -> Option<StageVerdict> {
    crate::policy_tokens::scan_compound_words_for_hard_deny_reason(allowed_roots, cwd, words)
        .map(StageVerdict::HardDeny)
}
