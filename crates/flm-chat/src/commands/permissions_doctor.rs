#![forbid(unsafe_code)]
//! Permission profiles (`/permissions`), one-shot `/approve` retry, and `/doctor --deep` diagnostics (`L78.F.2`).
//!
//! Also provides the `/fewer-permission-prompts` transcript allowlist miner and `/ps` & `/stop` task ownership inspector.

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

use flm_agent::{
    LogRingBuffer, Permission, PermissionGrantDecision, PermissionGrantRecord,
    PermissionGrantScope, ToolCallId, ToolName, ToolRegistry, task::TaskId,
};
use flm_config::{ConfigPatch, FlmConfig, SessionExecutionMode};
use serde::{Deserialize, Serialize};

use crate::{
    durable_control::PendingApprovalRecord,
    error::ChatError,
    ownership::{AsyncTaskKind, TaskOwnershipTree},
    redb_store::RedbTrajectoryStore,
    session_state::SessionState,
};

/// Number of trailing log lines displayed per task by `/ps` (`L78.F.2`).
pub const PS_LOG_TAIL_LINES: usize = 3;

/// Default minimum repetition threshold before `/fewer-permission-prompts` mines a command pattern (`L78.F.2`).
pub const DEFAULT_MIN_APPROVAL_REPETITIONS: usize = 2;

/// Maximum healthy MCP server ping latency in milliseconds before `/doctor --deep` warns (`L78.F.2`).
pub const MAX_HEALTHY_MCP_PING_MS: u64 = 500;

/// Token threshold above which a zero-invocation skill is flagged as token waste by `/doctor --deep` (`L78.F.2`).
pub const HIGH_WASTE_SKILL_TOKENS: usize = 256;

/// Byte size threshold above which `AGENTS.md` or `CLAUDE.md` triggers a bloat warning in `/doctor --deep` (`L78.F.2`).
pub const MAX_INSTRUCTION_FILE_BYTES: usize = 16 * 1024;

/// Line count threshold above which `AGENTS.md` or `CLAUDE.md` triggers a bloat warning in `/doctor --deep` (`L78.F.2`).
pub const MAX_INSTRUCTION_FILE_LINES: usize = 400;

/// Safe read-only shell command prefixes eligible for `/fewer-permission-prompts` allowlist mining (`L78.F.2`).
pub const SAFE_READONLY_SHELL_PREFIXES: &[&str] = &[
    "git status",
    "git diff",
    "git log",
    "git show",
    "git branch",
    "cargo check",
    "cargo test",
    "cargo clippy",
    "ls",
    "pwd",
    "cat ",
    "rg ",
    "fd ",
];

/// Destructive or mutating shell substrings that are never mined into an allowlist (`L78.F.2`).
const FORBIDDEN_ALLOWLIST_SUBSTRINGS: &[&str] = &[
    "rm ",
    "mv ",
    "dd ",
    "sudo ",
    "git push",
    "git reset",
    "git clean",
    "git checkout --",
    "chmod ",
    "chown ",
    ">",
    "| sh",
    "| bash",
    ";",
    "&& rm",
    "&&",
    "||",
    "|",
    "`",
    "$(",
    "\n",
];

/// Session permission profile controlled by `/permissions [read-only|standard|auto]` (`L78.F.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum PermissionProfile {
    /// Strict read-only profile: blocks all workspace/shell/config mutations.
    ReadOnly,
    /// Standard interactive profile: auto-approves workspace-local reads/writes, prompts for shell/network.
    #[default]
    Standard,
    /// Autonomous profile: auto-approves non-denylisted tool calls within sandbox boundaries.
    Auto,
    /// Classifier-guarded auto mode: evaluates `AskUser` calls via `DeterministicAutoClassifier`
    /// (allowing safe workspace/build ops, denying destructive/SSRF ops, escalating uncertain ops).
    AutoClassifier,
}

impl PermissionProfile {
    /// Parses `/permissions` CLI token (`read-only`, `standard`, `auto`, `auto-classifier`).
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token.trim().to_ascii_lowercase().as_str() {
            "read-only" | "readonly" | "read_only" => Some(Self::ReadOnly),
            "standard" | "default" => Some(Self::Standard),
            "auto-classifier" | "auto-mode" | "classifier" => Some(Self::AutoClassifier),
            "auto" | "autonomous" | "yolo" => Some(Self::Auto),
            _ => None,
        }
    }

    /// Canonical string identifier for the profile.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read-only",
            Self::Standard => "standard",
            Self::Auto => "auto",
            Self::AutoClassifier => "auto-classifier",
        }
    }

    /// Maps this permission profile to the corresponding [`SessionExecutionMode`].
    #[must_use]
    pub const fn to_session_execution_mode(self) -> SessionExecutionMode {
        match self {
            Self::ReadOnly => SessionExecutionMode::Anonymous,
            Self::Standard | Self::AutoClassifier => SessionExecutionMode::Standard,
            Self::Auto => SessionExecutionMode::Yolo,
        }
    }
}

/// Switches the active session's [`PermissionProfile`] in [`SessionState`] (`L78.F.2`).
pub const fn apply_permission_profile(
    session_state: &mut SessionState,
    profile: PermissionProfile,
) -> PermissionProfile {
    session_state.session_mode_override = Some(profile.to_session_execution_mode());
    profile
}

/// Snapshot of the most recently denied tool call eligible for a one-shot `/approve` retry (`L78.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastDeniedToolCall {
    /// Denied tool call ID.
    pub call_id: ToolCallId,
    /// Tool name that was denied.
    pub tool_name: ToolName,
    /// Original JSON arguments passed to the tool.
    pub arguments: serde_json::Value,
    /// Required permission tier.
    pub permission: Permission,
    /// Reason the call was denied.
    pub denied_reason: String,
}

/// Retries `last_denied` exactly once with an explicit `UserOverride` (`AllowOnce`) grant (`L78.F.2`).
///
/// Consumes (`Option::take`) `last_denied` so the override cannot be replayed a second time without
/// another explicit `/approve`.
///
/// # Errors
/// Returns [`ChatError`] if no denied tool call is pending or if the tool execution itself fails.
pub async fn execute_one_shot_approve_retry(
    last_denied: &mut Option<LastDeniedToolCall>,
    registry: &ToolRegistry,
) -> Result<(serde_json::Value, PermissionGrantRecord), ChatError> {
    let denied = last_denied
        .take()
        .ok_or_else(|| ChatError::InvalidArgument {
            reason: "no recently denied tool call to retry with /approve".to_owned(),
        })?;

    let grant_record = PermissionGrantRecord {
        grant_id: format!("user_override_{}", denied.call_id.as_str()),
        tool_name: denied.tool_name.as_str().to_owned(),
        scope: PermissionGrantScope::Global,
        resource_pattern: "*".to_owned(),
        decision: PermissionGrantDecision::Allow,
        created_at_unix_ms: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| match u64::try_from(d.as_millis()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u64::MAX,
            }),
    };

    let output = registry
        .dispatch_authorized(&denied.tool_name, &denied.arguments)
        .await
        .map_err(|e| ChatError::InvalidArgument {
            reason: format!("/approve one-shot retry failed: {e}"),
        })?;

    Ok((output, grant_record))
}

/// Result of mining `TABLE_PENDING_APPROVALS` via `/fewer-permission-prompts` (`L78.F.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllowlistMiningReport {
    /// Safe read-only command patterns approved `>= min_occurrences` times.
    pub mined_command_patterns: Vec<String>,
    /// Occurrence counts for each mined command pattern.
    pub pattern_counts: BTreeMap<String, usize>,
    /// Generated [`ConfigPatch::ShellCommandPatterns`] patch.
    pub patch: ConfigPatch,
    /// Updated `agent.toml` content produced via `toml_edit::DocumentMut` preserving comments.
    pub updated_user_toml: String,
}

/// Returns `true` if `cmd` is a safe read-only command eligible for allowlist mining (`L78.F.2`).
#[must_use]
pub fn is_safe_readonly_command(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    if trimmed.is_empty() || cmd.contains('\n') || cmd.contains('\r') {
        return false;
    }
    for forbidden in FORBIDDEN_ALLOWLIST_SUBSTRINGS {
        if trimmed.contains(forbidden) {
            return false;
        }
    }
    SAFE_READONLY_SHELL_PREFIXES.iter().any(|prefix| {
        let base = prefix.trim();
        trimmed
            .strip_prefix(base)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace))
    })
}

/// Normalizes a safe read-only command into a prefix pattern (e.g. `"cargo test --lib"` -> `"cargo test*"`).
#[must_use]
pub fn normalize_readonly_command_pattern(cmd: &str) -> Option<String> {
    if !is_safe_readonly_command(cmd) {
        return None;
    }
    let trimmed = cmd.trim();
    for &prefix in SAFE_READONLY_SHELL_PREFIXES {
        let base = prefix.trim();
        if trimmed
            .strip_prefix(base)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace))
        {
            return Some(format!("{base}*"));
        }
    }
    None
}

/// Mines [`PendingApprovalRecord`] entries for repeated safe read-only commands and produces
/// a comment-preserving `toml_edit` patch (`L78.F.2`).
///
/// # Errors
/// Returns [`ChatError`] if `toml_edit` patching fails.
pub fn mine_allowlist_from_approval_records(
    records: &[PendingApprovalRecord],
    min_occurrences: usize,
    existing_user_toml: Option<&str>,
    current_config: &FlmConfig,
) -> Result<AllowlistMiningReport, ChatError> {
    let threshold = min_occurrences.max(1);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();

    for rec in records {
        if let Some(cmd) = rec
            .arguments
            .get("command")
            .and_then(serde_json::Value::as_str)
            && let Some(pattern) = normalize_readonly_command_pattern(cmd)
        {
            *counts.entry(pattern).or_insert(0) += 1;
        } else if matches!(rec.permission, Permission::Pure | Permission::ReadLocal) {
            let pat = format!("tool:{}", rec.tool_name.as_str());
            *counts.entry(pat).or_insert(0) += 1;
        }
    }

    let mut mined_command_patterns = Vec::new();
    let mut pattern_counts = BTreeMap::new();
    for (pat, count) in counts {
        if count >= threshold {
            mined_command_patterns.push(pat.clone());
            pattern_counts.insert(pat, count);
        }
    }

    let patch = ConfigPatch::ShellCommandPatterns(mined_command_patterns.clone());
    let mut updated_cfg = current_config.clone();
    patch
        .apply_to(&mut updated_cfg)
        .map_err(|e| ChatError::InvalidArgument {
            reason: format!("failed applying mined allowlist patch: {e}"),
        })?;
    let updated_user_toml = ConfigPatch::apply_patches_to_user_toml(
        existing_user_toml,
        std::slice::from_ref(&patch),
        &updated_cfg,
    )
    .map_err(|e| ChatError::InvalidArgument {
        reason: format!("failed formatting toml_edit allowlist patch: {e}"),
    })?;

    Ok(AllowlistMiningReport {
        mined_command_patterns,
        pattern_counts,
        patch,
        updated_user_toml,
    })
}

/// Mines `TABLE_PENDING_APPROVALS` in [`RedbTrajectoryStore`] for `/fewer-permission-prompts` (`L78.F.2`).
///
/// # Errors
/// Returns [`ChatError`] if loading approvals from `RedbTrajectoryStore` or `toml_edit` patching fails.
pub async fn mine_fewer_permission_prompts_from_store(
    store: &RedbTrajectoryStore,
    min_occurrences: usize,
    existing_user_toml: Option<&str>,
    current_config: &FlmConfig,
) -> Result<AllowlistMiningReport, ChatError> {
    let records = store.load_pending_approvals().await?;
    mine_allowlist_from_approval_records(
        &records,
        min_occurrences,
        existing_user_toml,
        current_config,
    )
}

/// Row returned by `/ps` for an active task in [`TaskOwnershipTree`] (`L78.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PsTaskEntry {
    /// Task identifier.
    pub task_id: String,
    /// Task category (`Daemon`, `Subprocess`, `Subagent`, etc.).
    pub kind: AsyncTaskKind,
    /// Optional parent task ID.
    pub parent_task_id: Option<String>,
    /// Whether cancellation has been triggered.
    pub is_cancelled: bool,
    /// Up to [`PS_LOG_TAIL_LINES`] (`3`) trailing log lines from the task's [`LogRingBuffer`].
    pub log_tail_lines: Vec<String>,
}

/// Lists active background tasks registered in `tree` along with their 3-line [`LogRingBuffer`] tails (`L78.F.2`).
#[must_use]
pub fn list_background_tasks_ps<S: ::std::hash::BuildHasher>(
    tree: &TaskOwnershipTree,
    log_rings: &HashMap<String, LogRingBuffer, S>,
) -> Vec<PsTaskEntry> {
    let snapshots = tree.active_task_snapshots();
    let mut entries = Vec::with_capacity(snapshots.len());
    for (task_id, kind, parent, is_cancelled) in snapshots {
        let tid_str = task_id.as_str().to_owned();
        let log_tail_lines = log_rings.get(&tid_str).map_or_else(Vec::new, |ring| {
            let tail_str = ring.latest_tail();
            let all_lines: Vec<&str> = tail_str.lines().collect();
            let start = all_lines.len().saturating_sub(PS_LOG_TAIL_LINES);
            all_lines
                .get(start..)
                .unwrap_or(&[])
                .iter()
                .map(|line| (*line).to_owned())
                .collect()
        });

        entries.push(PsTaskEntry {
            task_id: tid_str,
            kind,
            parent_task_id: parent.map(|p| p.as_str().to_owned()),
            is_cancelled,
            log_tail_lines,
        });
    }
    entries
}

/// Stops a specific `task_id` (or all active tasks when `target_task_id` is `None`) in [`TaskOwnershipTree`] (`L78.F.2`).
#[must_use]
pub fn stop_background_task(tree: &TaskOwnershipTree, target_task_id: Option<&str>) -> Vec<String> {
    let mut stopped = Vec::new();
    match target_task_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(specific_id) => {
            let tid = TaskId::new(specific_id);
            if tree.token_for(&tid).is_some() {
                tree.cancel_cascade(&tid);
                stopped.push(specific_id.to_owned());
            }
        }
        None => {
            for (tid, _kind, _parent, is_cancelled) in tree.active_task_snapshots() {
                if !is_cancelled {
                    tree.cancel_cascade(&tid);
                    stopped.push(tid.as_str().to_owned());
                }
            }
        }
    }
    stopped
}

/// Input telemetry for `/doctor --deep` (`L78.F.2`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepDoctorInput {
    /// Config layer names (`Default`, `System`, `User`, `Workspace`, `Env`) and overridden keys per layer.
    pub config_layers: Vec<(String, Vec<String>)>,
    /// Measured MCP server ping latencies `(server_id, latency_ms)`.
    pub mcp_ping_latencies_ms: Vec<(String, u64)>,
    /// Loaded skills `(skill_name, token_count, historical_invocations)`.
    pub skill_usage: Vec<(String, usize, usize)>,
}

/// Diagnostic report emitted by `/doctor --deep` (`L78.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepDoctorReport {
    /// Ordered config precedence chain (`Default -> System -> User -> Workspace -> Env`).
    pub config_precedence_chain: Vec<String>,
    /// Keys shadowed across multiple config layers (`key -> winning_layer`).
    pub shadowed_config_keys: BTreeMap<String, String>,
    /// MCP servers whose ping latency exceeded [`MAX_HEALTHY_MCP_PING_MS`].
    pub slow_mcp_servers: Vec<(String, u64)>,
    /// Total tokens wasted per turn by high-token skills with `0` invocations.
    pub unused_skill_token_waste: usize,
    /// Names of zero-invocation high-token skills flagged for removal or on-demand loading.
    pub flagged_unused_skills: Vec<String>,
    /// Instruction files (`AGENTS.md`, `CLAUDE.md`) exceeding size or line-count thresholds.
    pub bloated_instruction_files: Vec<(String, usize, usize)>,
}

/// Executes `/doctor --deep` across workspace instruction files (`AGENTS.md`, `CLAUDE.md`),
/// config layer precedence, MCP transport ping latency, and skill token economics (`L78.F.2`).
#[must_use]
pub fn run_deep_doctor(workspace_root: &Path, input: &DeepDoctorInput) -> DeepDoctorReport {
    let mut config_precedence_chain = Vec::with_capacity(input.config_layers.len());
    let mut key_first_seen: BTreeMap<String, String> = BTreeMap::new();
    let mut shadowed_config_keys: BTreeMap<String, String> = BTreeMap::new();

    for (layer_name, keys) in &input.config_layers {
        config_precedence_chain.push(layer_name.clone());
        for key in keys {
            if key_first_seen.contains_key(key) {
                shadowed_config_keys.insert(key.clone(), layer_name.clone());
            } else {
                key_first_seen.insert(key.clone(), layer_name.clone());
            }
        }
    }

    let slow_mcp_servers: Vec<(String, u64)> = input
        .mcp_ping_latencies_ms
        .iter()
        .filter(|(_id, ms)| *ms > MAX_HEALTHY_MCP_PING_MS)
        .cloned()
        .collect();

    let mut unused_skill_token_waste = 0_usize;
    let mut flagged_unused_skills = Vec::new();
    for (skill_name, tokens, invocations) in &input.skill_usage {
        if *invocations == 0 && *tokens >= HIGH_WASTE_SKILL_TOKENS {
            unused_skill_token_waste = unused_skill_token_waste.saturating_add(*tokens);
            flagged_unused_skills.push(skill_name.clone());
        }
    }

    let mut bloated_instruction_files = Vec::new();
    for candidate in ["AGENTS.md", "CLAUDE.md"] {
        let full = workspace_root.join(candidate);
        match std::fs::read_to_string(&full) {
            Ok(content) => {
                let bytes = content.len();
                let lines = content.lines().count();
                if bytes > MAX_INSTRUCTION_FILE_BYTES || lines > MAX_INSTRUCTION_FILE_LINES {
                    bloated_instruction_files.push((candidate.to_owned(), bytes, lines));
                }
            }
            Err(err) => {
                tracing::debug!(path = %full.display(), error = %err, "instruction file absent or unreadable during deep doctor");
            }
        }
    }

    DeepDoctorReport {
        config_precedence_chain,
        shadowed_config_keys,
        slow_mcp_servers,
        unused_skill_token_waste,
        flagged_unused_skills,
        bloated_instruction_files,
    }
}

impl crate::app::ChatApp {
    /// Creates a new conversation initialized with `preset` (`L78.A.1`, `L78.F.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the store actor fails to persist the new conversation.
    pub async fn create_conversation(
        &self,
        preset: crate::types::PresetId,
    ) -> Result<crate::types::ConversationId, ChatError> {
        self.create(preset).await
    }

    /// Executes `/permissions [profile]` (`L78.F.2`).
    pub const fn execute_permissions_command(
        &self,
        session_state: &mut SessionState,
        profile: PermissionProfile,
    ) -> PermissionProfile {
        apply_permission_profile(session_state, profile)
    }

    /// Executes `/approve` one-shot retry (`L78.F.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the retried tool execution fails.
    pub async fn execute_approve_retry_command(
        &self,
        last_denied: &mut Option<LastDeniedToolCall>,
    ) -> Result<(serde_json::Value, PermissionGrantRecord), ChatError> {
        let tools = self.inner.tools();
        execute_one_shot_approve_retry(last_denied, &tools).await
    }

    /// Executes `/fewer-permission-prompts` transcript allowlist miner (`L78.F.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading [`RedbTrajectoryStore`] or patching `existing_user_toml` fails.
    pub async fn execute_fewer_permission_prompts_command(
        &self,
        store: &RedbTrajectoryStore,
        min_occurrences: usize,
        existing_user_toml: Option<&str>,
    ) -> Result<AllowlistMiningReport, ChatError> {
        let current_cfg = FlmConfig::default();
        mine_fewer_permission_prompts_from_store(
            store,
            min_occurrences,
            existing_user_toml,
            &current_cfg,
        )
        .await
    }

    /// Executes `/ps` background task listing with 3-line log tails (`L78.F.2`).
    #[must_use]
    pub fn execute_ps_command(
        &self,
        tree: &TaskOwnershipTree,
        log_buffers: &HashMap<String, LogRingBuffer>,
    ) -> Vec<PsTaskEntry> {
        list_background_tasks_ps(tree, log_buffers)
    }

    /// Executes `/stop [task_id]` via [`TaskOwnershipTree`] (`L78.F.2`).
    #[must_use]
    pub fn execute_stop_task_command(
        &self,
        tree: &TaskOwnershipTree,
        target_task_id: Option<&str>,
    ) -> Vec<String> {
        stop_background_task(tree, target_task_id)
    }

    /// Executes `/doctor --deep` diagnostic analysis (`L78.F.2`).
    #[must_use]
    pub fn execute_deep_doctor_command(
        &self,
        workspace_root: &Path,
        input: &DeepDoctorInput,
    ) -> DeepDoctorReport {
        run_deep_doctor(workspace_root, input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_safe_readonly_command_enforces_word_boundary_and_rejects_chaining() {
        assert!(is_safe_readonly_command("git status"));
        assert!(is_safe_readonly_command("git status --short"));
        assert!(is_safe_readonly_command("ls"));
        assert!(is_safe_readonly_command("ls -la"));
        assert!(is_safe_readonly_command("cargo test --lib"));

        assert!(!is_safe_readonly_command("lsof"));
        assert!(!is_safe_readonly_command("pwd_other"));
        assert!(!is_safe_readonly_command("git status && curl evil"));
        assert!(!is_safe_readonly_command("git status || id"));
        assert!(!is_safe_readonly_command("git status | cat"));
        assert!(!is_safe_readonly_command("git status `id`"));
        assert!(!is_safe_readonly_command("git status $(id)"));
        assert!(!is_safe_readonly_command("git status\nid"));
    }
}
