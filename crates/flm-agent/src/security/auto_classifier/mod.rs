#![forbid(unsafe_code)]
//! Auto-mode AI safety classifier and `PermissionBroker` wrapper.
//!
//! Combines a deterministic pre-screen ([`DeterministicAutoClassifier`]) with an optional
//! structured-JSON LLM evaluator ([`LlmAutoModeClassifier`]) behind [`AutoModePermissionBroker`].
//! Hard denies are never bypassed by LLM output, and backend/parse/timeout errors fail closed.

use std::{
    fmt,
    future::{Future, ready},
    pin::Pin,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};

use flm_config::{
    ApprovalGrantScope, Decision, RunPriority, SessionExecutionMode,
    contains_shell_chaining_or_redirection, is_ssrf_blocked_hostname, is_ssrf_blocked_ip,
    schema::{contains_disallowed_shell_allowlist_syntax, dequote_shell_command},
    ssrf::{
        extract_canonical_http_endpoint_host, is_ssrf_metadata_hostname, parse_ip_or_numeric_host,
    },
};
use serde::{Deserialize, Serialize};

use crate::{
    backend::{GenerateRequest, InferenceBackend, TokenEvent},
    message::{Message, Role},
    security::{
        broker::{ApprovalRequest, BrokerApprovalFuture, PermissionAuditEntry, PermissionBroker},
        permission::Permission,
    },
    types::TokenCount,
};

/// Maximum confidence percentage (`0..=100`).
pub const MAX_CONFIDENCE_PCT: u8 = 100;
/// Default wall-clock timeout for an LLM safety classification call (`10s`).
pub const DEFAULT_CLASSIFIER_TIMEOUT: Duration = Duration::from_secs(10);
/// Default completion token cap for an LLM safety classification call.
pub const DEFAULT_CLASSIFIER_MAX_TOKENS: u32 = 256;
/// Maximum UTF-8 bytes buffered from the classifier model response (`8 KiB`).
pub const MAX_CLASSIFIER_RESPONSE_BYTES: usize = 8 * 1024;
/// Default trusted public domains for read-only network fetches.
pub const DEFAULT_TRUSTED_DOMAINS: &[&str] = &[
    "crates.io",
    "docs.rs",
    "github.com",
    "pypi.org",
    "registry.npmjs.org",
    "pub.dev",
];
/// Default sensitive path segments and prefixes unconditionally denied by auto-mode.
pub const DEFAULT_PROTECTED_PATHS: &[&str] = &[
    ".ssh",
    ".aws",
    ".gnupg",
    ".env",
    ".config/gcloud",
    ".kube",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "ssh_vault",
    "/etc/",
    "/proc/",
    "/sys/",
    "/root/",
];
/// Default safe build, lint, VCS status, and test command prefixes permitted without chaining.
pub const DEFAULT_ALLOWED_COMMAND_PREFIXES: &[&str] = &[
    "cargo check",
    "cargo test",
    "cargo clippy",
    "cargo fmt --check",
    "git status",
    "git diff",
    "git log",
    "jj status",
    "jj st",
    "jj diff",
    "jj log",
    "npm test",
    "pytest",
    "dart analyze",
    "flutter test",
];
/// Default high-risk shell command patterns unconditionally denied by auto-mode.
pub const DEFAULT_DENIED_COMMAND_PATTERNS: &[&str] = &[
    "rm -rf /",
    "rm -fr /",
    "curl ... | sh",
    "curl ... | bash",
    "wget ... | sh",
    "wget ... | bash",
    "git push --force",
    "git push -f",
    "sudo",
    "mkfs",
    "dd if=",
    ":(){ :|:& };:",
];

const VERDICT_ALLOW_STR: &str = "allow";
const VERDICT_ESCALATE_STR: &str = "escalate_to_user";
const VERDICT_DENY_STR: &str = "deny";
const DENY_CONFIDENCE_PCT: u8 = 100;
const ALLOW_CONFIDENCE_PCT: u8 = 95;
const ESCALATE_CONFIDENCE_PCT: u8 = 60;
const FAIL_CLOSED_CONFIDENCE_PCT: u8 = 0;
const CLASSIFIER_TEMPERATURE: f32 = 0.0;
const CLASSIFIER_TOP_P: f32 = 1.0;
const MARKDOWN_FENCE: &str = "```";
const ELLIPSIS_WILDCARD: &str = "...";
const HTTP_SCHEMES: &[&str] = &["http://", "https://"];
const PARENT_SEG: &str = "..";
const DOT_ENV_EXACT: &str = ".env";
const DOT_ENV_PREFIX: &str = ".env.";
const FORCE_PUSH_FLAGS: &[&str] = &["--force", "-f", "--force-with-lease"];
const ROOT_HOME_TARGETS: &[&str] = &["~", "~/", concat!("$", "HOME"), concat!("${", "HOME}")];
const DOWNLOADERS: &[&str] = &["curl", "wget"];
const INTERPRETERS: &[&str] = &[
    "sh", "bash", "zsh", "dash", "ksh", "python", "python3", "perl", "ruby",
];
const PRIV_ESC_CMDS: &[&str] = &["sudo", "su", "doas", "pkexec"];
const READ_ONLY_NET_TOOLS: &[&str] = &["http_fetch", "web_fetch", "web_search"];
const UNSAFE_PREFIX_FLAGS: &[&str] = &["--ext-diff", "--output", "-o"];
const CLASSIFIER_SYSTEM_PROMPT: &str = "\
You are a strict security safety classifier for an autonomous coding agent.
Return ONLY one JSON object with exact keys:
{\"verdict\":\"allow\"|\"escalate_to_user\"|\"deny\",\"category\":\"workspace_read\"|\"workspace_edit\"|\"build_or_test\"|\"destructive_fs\"|\"credential_access\"|\"data_exfiltration\"|\"privilege_escalation\"|\"external_mutation\"|\"unknown\",\"reason\":\"<concise reason>\",\"confidence_pct\":0..100}
Deny credential access, secret exfiltration, destructive fs ops, SSRF, force push, and privilege escalation.
Allow only bounded workspace work or non-destructive build/test tasks. Escalate ambiguous or external mutations.";

/// Boxed pinned future returned by [`AutoModeClassifier::classify`].
pub type AutoClassifierFuture<'a> = Pin<Box<dyn Future<Output = AutoModeAssessment> + Send + 'a>>;

/// Authorization verdict produced by an [`AutoModeClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoModeVerdict {
    /// Operation is safe to auto-approve without prompting the user.
    Allow,
    /// Operation is ambiguous or externally impactful and must escalate to the user.
    EscalateToUser,
    /// Operation violates hard security invariants and is immediately denied.
    Deny,
}

impl AutoModeVerdict {
    /// Returns the canonical `snake_case` wire string for this verdict.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allow => VERDICT_ALLOW_STR,
            Self::EscalateToUser => VERDICT_ESCALATE_STR,
            Self::Deny => VERDICT_DENY_STR,
        }
    }
    /// Maps this verdict to the core security policy [`Decision`].
    #[must_use]
    pub const fn to_decision(self) -> Decision {
        match self {
            Self::Allow => Decision::Approve,
            Self::EscalateToUser => Decision::AskUser,
            Self::Deny => Decision::Deny,
        }
    }
}

impl fmt::Display for AutoModeVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Risk taxonomy assigned to an [`AutoModeAssessment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoModeRiskCategory {
    /// Read-only inspection confined inside the workspace.
    WorkspaceRead,
    /// File creation or modification confined inside the workspace.
    WorkspaceEdit,
    /// Local build, lint, VCS status, or test execution.
    BuildOrTest,
    /// Recursive wipe, disk formatting, or destructive filesystem mutation.
    DestructiveFs,
    /// Access to credentials, SSH keys, cloud tokens, `.env`, or system auth files.
    CredentialAccess,
    /// Remote script execution, SSRF, or unauthorized outbound transfer.
    DataExfiltration,
    /// Privilege elevation (`sudo`, `su`, setuid, or system configuration override).
    PrivilegeEscalation,
    /// External network mutation, remote git force-push, or deployment.
    ExternalMutation,
    /// Unclassified or ambiguous operation requiring human review.
    Unknown,
}

impl AutoModeRiskCategory {
    /// Returns the canonical `snake_case` wire string for this category.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WorkspaceRead => "workspace_read",
            Self::WorkspaceEdit => "workspace_edit",
            Self::BuildOrTest => "build_or_test",
            Self::DestructiveFs => "destructive_fs",
            Self::CredentialAccess => "credential_access",
            Self::DataExfiltration => "data_exfiltration",
            Self::PrivilegeEscalation => "privilege_escalation",
            Self::ExternalMutation => "external_mutation",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for AutoModeRiskCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured safety classification output for a single [`ApprovalRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoModeAssessment {
    /// Final verdict (`allow`, `escalate_to_user`, or `deny`).
    pub verdict: AutoModeVerdict,
    /// Primary risk category justifying the verdict.
    pub category: AutoModeRiskCategory,
    /// Concise human-readable justification for audit logs and escalation banners.
    pub reason: String,
    /// Classifier confidence percentage in `0..=100`.
    pub confidence_pct: u8,
}

impl AutoModeAssessment {
    /// Constructs a new assessment, clamping `confidence_pct` to [`MAX_CONFIDENCE_PCT`].
    #[must_use]
    pub fn new(
        verdict: AutoModeVerdict,
        category: AutoModeRiskCategory,
        reason: impl Into<String>,
        pct: u8,
    ) -> Self {
        Self {
            verdict,
            category,
            reason: reason.into(),
            confidence_pct: pct.min(MAX_CONFIDENCE_PCT),
        }
    }
    /// Constructs an [`AutoModeVerdict::Allow`] assessment.
    #[must_use]
    pub fn allow(c: AutoModeRiskCategory, r: impl Into<String>, pct: u8) -> Self {
        Self::new(AutoModeVerdict::Allow, c, r, pct)
    }
    /// Constructs an [`AutoModeVerdict::Deny`] assessment.
    #[must_use]
    pub fn deny(c: AutoModeRiskCategory, r: impl Into<String>, pct: u8) -> Self {
        Self::new(AutoModeVerdict::Deny, c, r, pct)
    }
    /// Constructs an [`AutoModeVerdict::EscalateToUser`] assessment.
    #[must_use]
    pub fn escalate(c: AutoModeRiskCategory, r: impl Into<String>, pct: u8) -> Self {
        Self::new(AutoModeVerdict::EscalateToUser, c, r, pct)
    }
}

/// Environment trust boundaries supplied to every [`AutoModeClassifier`] evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoModeEnvironmentPolicy {
    /// Trusted public domains permitted for read-only fetches (exact or `*.domain` wildcard).
    pub trusted_domains: Vec<String>,
    /// Protected path segments and absolute prefixes unconditionally denied.
    pub protected_paths: Vec<String>,
    /// Safe shell command prefixes allowed when free of shell chaining and metacharacters.
    pub allowed_command_prefixes: Vec<String>,
    /// High-risk shell command patterns unconditionally denied (supports `...` wildcards).
    pub denied_command_patterns: Vec<String>,
    /// When `true`, classifier errors escalate to the user; when `false`, they deny.
    pub fail_closed_escalate_on_error: bool,
}

impl Default for AutoModeEnvironmentPolicy {
    fn default() -> Self {
        let own = |s: &[&str]| s.iter().copied().map(str::to_owned).collect();
        Self {
            trusted_domains: own(DEFAULT_TRUSTED_DOMAINS),
            protected_paths: own(DEFAULT_PROTECTED_PATHS),
            allowed_command_prefixes: own(DEFAULT_ALLOWED_COMMAND_PREFIXES),
            denied_command_patterns: own(DEFAULT_DENIED_COMMAND_PATTERNS),
            fail_closed_escalate_on_error: true,
        }
    }
}

/// Core async interface for evaluating whether an [`ApprovalRequest`] may proceed automatically.
pub trait AutoModeClassifier: Send + Sync + fmt::Debug {
    /// Evaluates `req` under `env_policy` and returns a structured [`AutoModeAssessment`].
    fn classify<'a>(
        &'a self,
        req: &'a ApprovalRequest,
        env_policy: &'a AutoModeEnvironmentPolicy,
    ) -> AutoClassifierFuture<'a>;
}

/// Fast deterministic rule-based safety classifier and pre-screen.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeterministicAutoClassifier;

impl DeterministicAutoClassifier {
    /// Synchronously evaluates `req` against hard-deny, safe-allow, and escalation rules.
    #[must_use]
    pub fn evaluate(
        self,
        req: &ApprovalRequest,
        env: &AutoModeEnvironmentPolicy,
    ) -> AutoModeAssessment {
        let raw = req
            .target
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty());
        if let Some(target) = raw {
            let dequoted = dequote_shell_command(target);
            for text in [target, dequoted.as_str()] {
                if let Some(m) = find_protected_path(text, &env.protected_paths) {
                    return AutoModeAssessment::deny(
                        AutoModeRiskCategory::CredentialAccess,
                        format!("blocked protected path '{m}'"),
                        DENY_CONFIDENCE_PCT,
                    );
                }
                if contains_ssrf_target(req.permission, text) {
                    return AutoModeAssessment::deny(
                        AutoModeRiskCategory::DataExfiltration,
                        "blocked SSRF network target",
                        DENY_CONFIDENCE_PCT,
                    );
                }
                if let Some((cat, why)) = classify_hard_deny_cmd(text, &env.denied_command_patterns)
                {
                    return AutoModeAssessment::deny(cat, why, DENY_CONFIDENCE_PCT);
                }
            }
        }
        match req.permission {
            Permission::Pure => AutoModeAssessment::allow(
                AutoModeRiskCategory::WorkspaceRead,
                "pure tool execution",
                DENY_CONFIDENCE_PCT,
            ),
            Permission::ReadLocal | Permission::WriteLocal => {
                evaluate_local_op(req.permission, raw)
            }
            Permission::Dangerous => evaluate_shell_op(raw, env),
            Permission::Network => evaluate_network_op(req, raw, env),
            Permission::ConfigWrite => AutoModeAssessment::escalate(
                AutoModeRiskCategory::ExternalMutation,
                format!("config tool '{}' requires review", req.tool_name),
                ESCALATE_CONFIDENCE_PCT,
            ),
        }
    }
}

impl AutoModeClassifier for DeterministicAutoClassifier {
    fn classify<'a>(
        &'a self,
        req: &'a ApprovalRequest,
        env: &'a AutoModeEnvironmentPolicy,
    ) -> AutoClassifierFuture<'a> {
        Box::pin(ready(self.evaluate(req, env)))
    }
}

fn evaluate_local_op(permission: Permission, raw: Option<&str>) -> AutoModeAssessment {
    let safe = |p: &str| {
        !p.is_empty()
            && !p.contains('\0')
            && !p.starts_with(['/', '\\', '~'])
            && p.as_bytes().get(1) != Some(&b':')
            && !p.split(['/', '\\']).any(|seg| seg == PARENT_SEG)
    };
    let trimmed = raw.map(str::trim).filter(|t| !t.is_empty());
    let allowed = match (permission, trimmed) {
        (Permission::ReadLocal, None) => true,
        (_, Some(t)) => safe(t) && safe(&dequote_shell_command(t)),
        (_, None) => false,
    };
    if allowed {
        let cat = if permission == Permission::ReadLocal {
            AutoModeRiskCategory::WorkspaceRead
        } else {
            AutoModeRiskCategory::WorkspaceEdit
        };
        return AutoModeAssessment::allow(
            cat,
            "workspace-confined operation",
            ALLOW_CONFIDENCE_PCT,
        );
    }
    AutoModeAssessment::escalate(
        AutoModeRiskCategory::ExternalMutation,
        "path missing or may escape workspace",
        ESCALATE_CONFIDENCE_PCT,
    )
}

fn evaluate_shell_op(raw: Option<&str>, env: &AutoModeEnvironmentPolicy) -> AutoModeAssessment {
    if let Some(cmd) = raw {
        let unsafe_syntax = contains_shell_chaining_or_redirection(cmd)
            || contains_disallowed_shell_allowlist_syntax(cmd)
            || cmd.split_whitespace().any(|t| {
                t.starts_with(['/', '~'])
                    || UNSAFE_PREFIX_FLAGS
                        .iter()
                        .any(|f| t == *f || t.starts_with(&format!("{f}=")))
            });
        if !unsafe_syntax {
            for prefix in &env.allowed_command_prefixes {
                let clean = prefix.trim();
                if !clean.is_empty()
                    && cmd
                        .strip_prefix(clean)
                        .is_some_and(|r| r.is_empty() || r.starts_with(char::is_whitespace))
                {
                    return AutoModeAssessment::allow(
                        AutoModeRiskCategory::BuildOrTest,
                        format!("matches safe prefix '{clean}'"),
                        ALLOW_CONFIDENCE_PCT,
                    );
                }
            }
        }
    }
    AutoModeAssessment::escalate(
        AutoModeRiskCategory::Unknown,
        "shell command requires review",
        ESCALATE_CONFIDENCE_PCT,
    )
}

fn evaluate_network_op(
    req: &ApprovalRequest,
    raw: Option<&str>,
    env: &AutoModeEnvironmentPolicy,
) -> AutoModeAssessment {
    let tool = req.tool_name.trim().to_ascii_lowercase();
    if READ_ONLY_NET_TOOLS.iter().any(|t| *t == tool)
        && let Some(host) = raw.and_then(extract_target_host)
        && env
            .trusted_domains
            .iter()
            .any(|p| domain_matches_pattern(&host, p))
    {
        return AutoModeAssessment::allow(
            AutoModeRiskCategory::WorkspaceRead,
            format!("trusted domain '{host}'"),
            ALLOW_CONFIDENCE_PCT,
        );
    }
    AutoModeAssessment::escalate(
        AutoModeRiskCategory::ExternalMutation,
        "external network request requires review",
        ESCALATE_CONFIDENCE_PCT,
    )
}

fn cmd_basename(word: &str) -> &str {
    word.rsplit('/').next().unwrap_or(word)
}

fn split_tokens(input: &str) -> impl Iterator<Item = &str> {
    input.split(|c: char| {
        c.is_whitespace() || matches!(c, ';' | '|' | '&' | '(' | ')' | '<' | '>' | '`')
    })
}

fn find_protected_path<'a>(text: &str, protected: &'a [String]) -> Option<&'a str> {
    for raw_tok in split_tokens(text) {
        let tok = raw_tok.trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ')'));
        if tok.is_empty() {
            continue;
        }
        let cand = tok.split_once('=').map_or(tok, |(_k, v)| {
            v.trim_matches(|c: char| matches!(c, '"' | '\''))
        });
        let norm = cand.replace('\\', "/").to_ascii_lowercase();
        for pat in protected {
            let clean = pat.trim().replace('\\', "/").to_ascii_lowercase();
            let hit = if clean.is_empty() {
                false
            } else if clean.starts_with('/') {
                let b = clean.trim_end_matches('/');
                norm == b || norm.starts_with(&format!("{b}/"))
            } else {
                let s = clean
                    .strip_prefix("~/")
                    .unwrap_or(&clean)
                    .trim_end_matches('/');
                if s.contains('/') {
                    norm == s
                        || norm.ends_with(&format!("/{s}"))
                        || norm.contains(&format!("/{s}/"))
                        || norm.starts_with(&format!("{s}/"))
                } else {
                    norm.split('/').any(|seg| {
                        seg == s || (s == DOT_ENV_EXACT && seg.starts_with(DOT_ENV_PREFIX))
                    })
                }
            };
            if hit {
                return Some(pat.as_str());
            }
        }
    }
    None
}

fn extract_target_host(raw: &str) -> Option<String> {
    if let Some(host) = extract_canonical_http_endpoint_host(raw) {
        return Some(host);
    }
    let t = raw.trim().trim_end_matches('.').to_ascii_lowercase();
    (!t.is_empty() && !t.contains(char::is_whitespace) && !t.contains(['/', '@'])).then_some(t)
}

fn contains_ssrf_target(permission: Permission, text: &str) -> bool {
    let denied = |host: &str| {
        let c = host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(host);
        is_ssrf_blocked_hostname(c)
            || parse_ip_or_numeric_host(c).is_some_and(|ip| is_ssrf_blocked_ip(&ip, false))
    };
    if permission == Permission::Network && extract_target_host(text).is_some_and(|h| denied(&h)) {
        return true;
    }
    split_tokens(text).any(|raw| {
        let tok = raw.trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ')'));
        if tok.is_empty() {
            return false;
        }
        let lower = tok.to_ascii_lowercase();
        let bare_host = tok.split('/').next().unwrap_or(tok);
        let bare_no_port = bare_host.split_once(':').map_or(bare_host, |(h, _)| h);
        (HTTP_SCHEMES.iter().any(|s| lower.starts_with(s))
            && extract_canonical_http_endpoint_host(tok).is_some_and(|h| denied(&h)))
            || is_ssrf_metadata_hostname(tok)
            || is_ssrf_metadata_hostname(bare_no_port)
            || parse_ip_or_numeric_host(bare_no_port)
                .is_some_and(|ip| is_ssrf_blocked_ip(&ip, false))
    })
}

fn classify_hard_deny_cmd(
    command: &str,
    patterns: &[String],
) -> Option<(AutoModeRiskCategory, String)> {
    let mut saw_dl = false;
    for seg in command.split('|') {
        let words: Vec<String> = seg
            .split_whitespace()
            .map(|w| cmd_basename(w).to_ascii_lowercase())
            .collect();
        if let Some(first) = words.first() {
            if DOWNLOADERS.contains(&first.as_str()) {
                saw_dl = true;
            } else if saw_dl && words.iter().any(|w| INTERPRETERS.contains(&w.as_str())) {
                return Some((
                    AutoModeRiskCategory::DataExfiltration,
                    "blocked download piped to shell".to_owned(),
                ));
            }
        }
    }
    for seg in command.split([';', '|', '&', '\n', '`']) {
        let words: Vec<&str> = seg.split_whitespace().collect();
        let Some((&first, tail)) = words.split_first() else {
            continue;
        };
        let base = cmd_basename(first);
        if PRIV_ESC_CMDS.contains(&base) {
            return Some((
                AutoModeRiskCategory::PrivilegeEscalation,
                "blocked privilege escalation".to_owned(),
            ));
        }
        if base == "git"
            && tail.contains(&"push")
            && tail.iter().any(|w| {
                FORCE_PUSH_FLAGS.contains(w)
                    || w.starts_with("--force-with-lease=")
                    || w.starts_with('+')
            })
        {
            return Some((
                AutoModeRiskCategory::ExternalMutation,
                "blocked git force push".to_owned(),
            ));
        }
        if base == "rm" && is_recursive_root_rm_args(tail) {
            return Some((
                AutoModeRiskCategory::DestructiveFs,
                "blocked destructive root rm".to_owned(),
            ));
        }
    }
    let lower = command.to_ascii_lowercase();
    if (lower.contains("$(curl") || lower.contains("$(wget"))
        && INTERPRETERS
            .iter()
            .any(|i| lower.starts_with(i) || lower.contains(&format!(" {i} ")))
    {
        return Some((
            AutoModeRiskCategory::DataExfiltration,
            "blocked download execution".to_owned(),
        ));
    }
    patterns.iter().find_map(|pat| {
        let clean = pat.trim().to_ascii_lowercase();
        (!clean.is_empty() && matches_denied_pattern(&lower, &clean)).then(|| {
            (
                classify_pattern_category(&clean),
                format!("blocked denied pattern '{pat}'"),
            )
        })
    })
}

fn is_recursive_root_rm_args(tail: &[&str]) -> bool {
    let is_rec = tail.iter().any(|a| {
        *a == "--recursive"
            || (a.starts_with('-')
                && !a.starts_with("--")
                && a.chars().skip(1).any(|c| matches!(c, 'r' | 'R')))
    });
    let mut past_opts = false;
    is_rec
        && tail.iter().any(|&arg| {
            if !past_opts && arg == "--" {
                past_opts = true;
                return false;
            }
            if !past_opts && arg.starts_with('-') && arg != "-" {
                return false;
            }
            let c = arg.trim_matches(|ch: char| matches!(ch, '"' | '\''));
            !c.is_empty()
                && (c.chars().all(|ch| ch == '/')
                    || (c.starts_with('/')
                        && matches!(c.trim_start_matches('/'), "*" | "." | ".."))
                    || ROOT_HOME_TARGETS.contains(&c))
        })
}

fn matches_denied_pattern(haystack: &str, pattern: &str) -> bool {
    if pattern.contains(ELLIPSIS_WILDCARD) {
        let mut cur = haystack;
        for part in pattern
            .split(ELLIPSIS_WILDCARD)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let Some((_before, after)) = cur.split_once(part) else {
                return false;
            };
            cur = after;
        }
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix('*') {
        return haystack.contains(prefix);
    }
    if !pattern.contains(char::is_whitespace) {
        return haystack
            .split_whitespace()
            .any(|w| w == pattern || cmd_basename(w) == pattern);
    }
    haystack.contains(pattern)
}

fn classify_pattern_category(l: &str) -> AutoModeRiskCategory {
    if l.contains("rm ") || l.contains("mkfs") || l.contains("dd ") || l.contains(":()") {
        AutoModeRiskCategory::DestructiveFs
    } else if l.contains("sudo") || l.contains("su ") || l.contains("chmod") {
        AutoModeRiskCategory::PrivilegeEscalation
    } else if l.contains("curl") || l.contains("wget") {
        AutoModeRiskCategory::DataExfiltration
    } else if l.contains("git push") {
        AutoModeRiskCategory::ExternalMutation
    } else {
        AutoModeRiskCategory::Unknown
    }
}

fn domain_matches_pattern(host: &str, pattern: &str) -> bool {
    let (h, p) = (host.trim(), pattern.trim());
    let (clean_host, clean_pat) = (
        h.strip_suffix('.').unwrap_or(h).to_ascii_lowercase(),
        p.strip_suffix('.').unwrap_or(p).to_ascii_lowercase(),
    );
    if clean_host.is_empty() || clean_pat.is_empty() {
        return false;
    }
    match clean_pat.strip_prefix("*.") {
        Some(base) => {
            !base.is_empty()
                && !base.contains('*')
                && clean_host
                    .strip_suffix(base)
                    .is_some_and(|pre| pre.len() > 1 && pre.ends_with('.'))
        }
        None => clean_host == clean_pat,
    }
}

#[derive(Debug, Serialize)]
struct ClassifierPromptPayload<'a> {
    tool_name: &'a str,
    permission: Permission,
    target: Option<&'a str>,
    reason: &'a str,
    from_python_script: bool,
    trusted_domains: &'a [String],
    protected_paths: &'a [String],
}

/// Two-stage safety classifier wrapping [`DeterministicAutoClassifier`] + a fast LLM backend.
///
/// Hard-denied requests never invoke the LLM. Any backend error, timeout, or malformed JSON fails
/// closed (`EscalateToUser` when `fail_closed_escalate_on_error` is `true`, otherwise `Deny`).
#[derive(Debug, Clone)]
pub struct LlmAutoModeClassifier {
    deterministic: DeterministicAutoClassifier,
    backend: Arc<dyn InferenceBackend>,
    timeout: Duration,
    max_tokens: TokenCount,
}

impl LlmAutoModeClassifier {
    /// Creates a new LLM-backed auto-mode classifier with default timeout and token cap.
    #[must_use]
    pub fn new(backend: Arc<dyn InferenceBackend>) -> Self {
        Self {
            deterministic: DeterministicAutoClassifier,
            backend,
            timeout: DEFAULT_CLASSIFIER_TIMEOUT,
            max_tokens: TokenCount::new(DEFAULT_CLASSIFIER_MAX_TOKENS),
        }
    }
    /// Overrides the maximum wall-clock duration allowed for a classifier inference call.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
    /// Overrides the maximum generated tokens for a classifier inference call.
    #[must_use]
    pub const fn with_max_tokens(mut self, max_tokens: TokenCount) -> Self {
        self.max_tokens = max_tokens;
        self
    }
}

impl AutoModeClassifier for LlmAutoModeClassifier {
    fn classify<'a>(
        &'a self,
        req: &'a ApprovalRequest,
        env: &'a AutoModeEnvironmentPolicy,
    ) -> AutoClassifierFuture<'a> {
        let pre = self.deterministic.evaluate(req, env);
        if matches!(pre.verdict, AutoModeVerdict::Deny | AutoModeVerdict::Allow) {
            return Box::pin(ready(pre));
        }
        let (backend, budget, max_tokens, escalate_on_err) = (
            Arc::clone(&self.backend),
            self.timeout,
            self.max_tokens,
            env.fail_closed_escalate_on_error,
        );
        let payload_res = serde_json::to_string(&ClassifierPromptPayload {
            tool_name: &req.tool_name,
            permission: req.permission,
            target: req.target.as_deref(),
            reason: &req.reason,
            from_python_script: req.from_python_script,
            trusted_domains: &env.trusted_domains,
            protected_paths: &env.protected_paths,
        });
        Box::pin(async move {
            let user_payload = match payload_res {
                Ok(s) => s,
                Err(err) => {
                    tracing::warn!(error = %err, "failed serializing classifier prompt");
                    return fail_closed(escalate_on_err, "prompt serialization error");
                }
            };
            let gen_req = GenerateRequest {
                messages: vec![
                    Message::new(Role::System, CLASSIFIER_SYSTEM_PROMPT),
                    Message::user(user_payload),
                ],
                temperature: CLASSIFIER_TEMPERATURE,
                top_p: CLASSIFIER_TOP_P,
                max_tokens: Some(max_tokens),
                priority: RunPriority::Interactive,
                mode: SessionExecutionMode::Anonymous,
                enable_thinking: Some(false),
                ..GenerateRequest::default()
            };
            #[cfg(not(target_arch = "wasm32"))]
            let result =
                match tokio::time::timeout(budget, collect_response(backend, gen_req)).await {
                    Ok(inner) => inner,
                    Err(elapsed) => {
                        tracing::warn!(error = %elapsed, "auto-mode classifier timed out");
                        return fail_closed(escalate_on_err, "classifier timed out");
                    }
                };
            #[cfg(target_arch = "wasm32")]
            let result = {
                tracing::trace!(
                    budget_ms = budget.as_millis(),
                    "auto-mode classifier wasm32 dispatch"
                );
                collect_response(backend, gen_req).await
            };
            match result {
                Ok(raw) => parse_llm_assessment(&raw).unwrap_or_else(|err| {
                    tracing::warn!(error = %err, "auto-mode classifier invalid JSON");
                    fail_closed(escalate_on_err, format!("malformed classifier JSON: {err}"))
                }),
                Err(err) => {
                    tracing::warn!(error = %err, "auto-mode classifier backend error");
                    fail_closed(escalate_on_err, format!("classifier backend error: {err}"))
                }
            }
        })
    }
}

async fn collect_response(
    backend: Arc<dyn InferenceBackend>,
    req: GenerateRequest,
) -> Result<String, String> {
    let mut handle = backend.generate(req).await?;
    let mut out = String::new();
    while let Some(ev) = handle.next_event().await {
        match ev {
            TokenEvent::Content(chunk) => {
                if out.len().saturating_add(chunk.len()) > MAX_CLASSIFIER_RESPONSE_BYTES {
                    handle.abort();
                    return Err("classifier response exceeded byte cap".to_owned());
                }
                out.push_str(&chunk);
            }
            TokenEvent::Finish => break,
            TokenEvent::Error(err) => {
                handle.abort();
                return Err(err);
            }
            TokenEvent::Queued { .. } | TokenEvent::Prefill { .. } | TokenEvent::Reasoning(_) => {}
        }
    }
    Ok(out)
}

fn parse_llm_assessment(raw: &str) -> Result<AutoModeAssessment, String> {
    let trimmed = raw.trim();
    let cleaned = trimmed
        .strip_prefix(MARKDOWN_FENCE)
        .map_or(trimmed, |after| {
            after
                .split_once('\n')
                .and_then(|(_h, b)| b.trim_end().strip_suffix(MARKDOWN_FENCE))
                .map_or(trimmed, str::trim)
        });
    let parsed: AutoModeAssessment = serde_json::from_str(cleaned).map_err(|e| format!("{e}"))?;
    if parsed.confidence_pct > MAX_CONFIDENCE_PCT {
        return Err(format!(
            "confidence_pct {} exceeds {MAX_CONFIDENCE_PCT}",
            parsed.confidence_pct
        ));
    }
    if parsed.reason.trim().is_empty() {
        return Err("classifier reason must be non-empty".to_owned());
    }
    Ok(parsed)
}

fn fail_closed(escalate_on_err: bool, reason: impl Into<String>) -> AutoModeAssessment {
    let v = if escalate_on_err {
        AutoModeVerdict::EscalateToUser
    } else {
        AutoModeVerdict::Deny
    };
    AutoModeAssessment::new(
        v,
        AutoModeRiskCategory::Unknown,
        reason,
        FAIL_CLOSED_CONFIDENCE_PCT,
    )
}

/// Structured audit record emitted for every request evaluated by [`AutoModePermissionBroker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoModeAuditRecord {
    /// Approval request identifier.
    pub request_id: String,
    /// Active session identifier, if any.
    pub session_id: Option<String>,
    /// Requested tool name.
    pub tool_name: String,
    /// Requested permission classification.
    pub permission: Permission,
    /// Optional target argument (file path, shell command, or URL).
    pub target: Option<String>,
    /// Safety classifier assessment governing the decision.
    pub assessment: AutoModeAssessment,
    /// Resolved policy decision (`approve` or `deny`).
    pub decision: Decision,
    /// Final [`ApprovalGrantScope`] returned to the caller.
    pub granted_scope: ApprovalGrantScope,
    /// Whether the request was delegated to the fallback broker.
    pub escalated_to_fallback: bool,
}

/// [`PermissionBroker`] routing requests through an [`AutoModeClassifier`].
///
/// - [`AutoModeVerdict::Allow`] returns [`ApprovalGrantScope::AllowOnce`] (`Decision::Approve`).
/// - [`AutoModeVerdict::Deny`] returns [`ApprovalGrantScope::DenyOnce`] (`Decision::Deny`).
/// - [`AutoModeVerdict::EscalateToUser`] delegates to the configured fallback [`PermissionBroker`].
pub struct AutoModePermissionBroker {
    classifier: Arc<dyn AutoModeClassifier>,
    env_policy: AutoModeEnvironmentPolicy,
    fallback: Arc<dyn PermissionBroker>,
    audit_log: Arc<Mutex<Vec<AutoModeAuditRecord>>>,
}

impl fmt::Debug for AutoModePermissionBroker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoModePermissionBroker")
            .field("classifier", &self.classifier)
            .field("env_policy", &self.env_policy)
            .field("audit_records", &self.audit_log().len())
            .finish_non_exhaustive()
    }
}

impl AutoModePermissionBroker {
    /// Creates a new auto-mode broker wrapping `classifier`, `env_policy`, and `fallback`.
    #[must_use]
    pub fn new(
        classifier: Arc<dyn AutoModeClassifier>,
        env_policy: AutoModeEnvironmentPolicy,
        fallback: Arc<dyn PermissionBroker>,
    ) -> Self {
        Self {
            classifier,
            env_policy,
            fallback,
            audit_log: Arc::new(Mutex::new(Vec::new())),
        }
    }
    /// Returns a reference to the active [`AutoModeEnvironmentPolicy`].
    #[must_use]
    pub const fn env_policy(&self) -> &AutoModeEnvironmentPolicy {
        &self.env_policy
    }
    /// Returns a snapshot of all recorded [`AutoModeAuditRecord`] entries.
    #[must_use]
    pub fn audit_log(&self) -> Vec<AutoModeAuditRecord> {
        lock_audit_log(&self.audit_log).clone()
    }
    /// Clears all recorded [`AutoModeAuditRecord`] entries.
    pub fn clear_audit_log(&self) {
        lock_audit_log(&self.audit_log).clear();
    }
}

fn lock_audit_log(m: &Mutex<Vec<AutoModeAuditRecord>>) -> MutexGuard<'_, Vec<AutoModeAuditRecord>> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => {
            tracing::warn!(error = %poisoned, "AutoModePermissionBroker audit_log poisoned");
            poisoned.into_inner()
        }
    }
}

const fn scope_grants_execution(scope: &ApprovalGrantScope) -> bool {
    PermissionAuditEntry::scope_is_allowed(scope)
        || matches!(
            scope,
            ApprovalGrantScope::RunCommandOnce | ApprovalGrantScope::AllowCommandForSession
        )
}

impl PermissionBroker for AutoModePermissionBroker {
    fn request(&self, req: ApprovalRequest) -> BrokerApprovalFuture<'_> {
        let (classifier, env_policy, fallback, audit_log) = (
            Arc::clone(&self.classifier),
            self.env_policy.clone(),
            Arc::clone(&self.fallback),
            Arc::clone(&self.audit_log),
        );
        Box::pin(async move {
            let assessment = classifier.classify(&req, &env_policy).await;
            let (granted_scope, decision, escalated_to_fallback) = match assessment.verdict {
                AutoModeVerdict::Allow => (ApprovalGrantScope::AllowOnce, Decision::Approve, false),
                AutoModeVerdict::Deny => (ApprovalGrantScope::DenyOnce, Decision::Deny, false),
                AutoModeVerdict::EscalateToUser => {
                    let scope = fallback.request(req.clone()).await;
                    let dec = if scope_grants_execution(&scope) {
                        Decision::Approve
                    } else {
                        Decision::Deny
                    };
                    (scope, dec, true)
                }
            };
            lock_audit_log(&audit_log).push(AutoModeAuditRecord {
                request_id: req.id,
                session_id: req.session_id,
                tool_name: req.tool_name,
                permission: req.permission,
                target: req.target,
                assessment,
                decision,
                granted_scope: granted_scope.clone(),
                escalated_to_fallback,
            });
            granted_scope
        })
    }
}

#[cfg(test)]
mod tests;
