//! Security policies, decision evaluation, and conversation-scoped permission grants.
//!
//! Provides the authorization model controlling whether tool invocations are
//! automatically approved, require interactive user confirmation, or are denied.

use std::collections::{HashMap, HashSet};

pub use flm_config::{DECISION_APPROVE_STR, DECISION_ASK_USER_STR, DECISION_DENY_STR, Decision};
use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    types::{ConversationId, ToolName},
};

/// Strongly typed errors in policy configuration and evaluation.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum PolicyError {
    /// Dangerous permission cannot be remembered or granted for a conversation.
    #[error("permission '{0}' is dangerous and cannot be granted or remembered across turns")]
    DangerousCannotBeGranted(Permission),

    /// A tool was explicitly denied by security policy.
    #[error("tool '{tool}' denied by security policy (permission: '{permission}')")]
    Denied {
        /// Name of the denied tool.
        tool: ToolName,
        /// Permission class of the denied tool.
        permission: Permission,
    },
}

/// Scope of a durable permission grant (`L73.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "target", rename_all = "snake_case")]
pub enum PermissionGrantScope {
    /// Applies globally across all workspaces and conversations.
    Global,
    /// Applies within a specific workspace directory tree.
    Workspace(std::path::PathBuf),
    /// Applies within a specific conversation (`ConversationId`).
    Conversation(ConversationId),
}

/// Persisted authorization decision for a [`PermissionGrantRecord`] (`L73.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionGrantDecision {
    /// Approve matching tool invocations without prompting.
    Allow,
    /// Deny matching tool invocations immediately.
    Deny,
}

impl PermissionGrantDecision {
    /// Converts this grant decision into a runtime [`Decision`].
    #[must_use]
    pub const fn to_decision(self) -> Decision {
        match self {
            Self::Allow => Decision::Approve,
            Self::Deny => Decision::Deny,
        }
    }
}

/// Durable OS-agnostic permission grant record persisted in `TABLE_PERMISSION_GRANTS` (`L73.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionGrantRecord {
    /// Unique identifier for the grant record.
    pub grant_id: String,
    /// Scope of the grant (`Global`, `Workspace(PathBuf)`, or `Conversation(ConversationId)`).
    pub scope: PermissionGrantScope,
    /// Tool name matched by this grant (or `"*"` for all tools).
    pub tool_name: String,
    /// Resource pattern matched by this grant (path prefix, glob pattern, command prefix, or `"*"`).
    pub resource_pattern: String,
    /// Persisted decision (`Allow` or `Deny`).
    pub decision: PermissionGrantDecision,
    /// Creation timestamp in Unix milliseconds.
    pub created_at_unix_ms: u64,
}

impl PermissionGrantRecord {
    /// Evaluates whether this grant record applies to the given tool, resource, workspace, and conversation.
    #[must_use]
    pub fn matches_invocation(
        &self,
        tool: &ToolName,
        resource: Option<&str>,
        workspace: Option<&std::path::Path>,
        conv_id: Option<&ConversationId>,
    ) -> bool {
        if self.tool_name != "*" && self.tool_name != tool.as_str() {
            return false;
        }
        let resolved_ws = match workspace {
            Some(w) => match flm_config::security::try_resolve_path_preserving_nonexistent(w) {
                Ok(resolved) => Some(resolved),
                Err(err) => {
                    tracing::trace!(
                        error = %err,
                        workspace = %w.display(),
                        "failed resolving workspace root in PermissionGrantRecord::matches_invocation"
                    );
                    None
                }
            },
            None => None,
        };
        let scope_ok = match &self.scope {
            PermissionGrantScope::Global => true,
            PermissionGrantScope::Workspace(ws_root) => {
                let Ok(canon_ws_root) =
                    flm_config::security::try_resolve_path_preserving_nonexistent(ws_root)
                else {
                    return false;
                };
                resolved_ws
                    .as_ref()
                    .is_some_and(|w| w == &canon_ws_root || w.starts_with(&canon_ws_root))
                    || resource.is_some_and(|r| {
                        let r_path = std::path::Path::new(r);
                        r_path.is_absolute()
                            && flm_config::security::try_resolve_path_preserving_nonexistent(r_path)
                                .is_ok_and(|cr| {
                                    cr == canon_ws_root || cr.starts_with(&canon_ws_root)
                                })
                    })
            }
            PermissionGrantScope::Conversation(grant_cid) => conv_id == Some(grant_cid),
        };
        if !scope_ok {
            return false;
        }
        let pat = self.resource_pattern.trim();
        if pat == "*" || pat.is_empty() {
            return true;
        }
        let Some(res) = resource else {
            return false;
        };
        let res_trimmed = res.trim();
        if pat.ends_with('*') {
            let looks_like_path_wildcard = pat.starts_with('/')
                || pat.starts_with("~/")
                || pat.starts_with("~\\")
                || pat.contains('/')
                || pat.contains('\\');
            if looks_like_path_wildcard {
                let raw_base = pat.trim_end_matches('*').trim_end_matches(['/', '\\']);
                let base_path = if raw_base.is_empty() && pat.starts_with('/') {
                    std::path::PathBuf::from("/")
                } else {
                    let bp = std::path::Path::new(raw_base);
                    if bp.is_absolute()
                        || raw_base.starts_with("~/")
                        || raw_base.starts_with("~\\")
                        || raw_base == "~"
                    {
                        bp.to_path_buf()
                    } else if let Some(ref ws) = resolved_ws {
                        ws.join(bp)
                    } else {
                        bp.to_path_buf()
                    }
                };
                let Ok(canon_base) =
                    flm_config::security::try_resolve_path_preserving_nonexistent(&base_path)
                else {
                    return false;
                };
                let res_path = if std::path::Path::new(res_trimmed).is_absolute()
                    || res_trimmed.starts_with("~/")
                    || res_trimmed.starts_with("~\\")
                    || res_trimmed == "~"
                {
                    std::path::PathBuf::from(res_trimmed)
                } else if let Some(ref ws) = resolved_ws {
                    ws.join(res_trimmed)
                } else {
                    std::path::PathBuf::from(res_trimmed)
                };
                let Ok(canon_res) =
                    flm_config::security::try_resolve_path_preserving_nonexistent(&res_path)
                else {
                    return false;
                };
                if pat.ends_with("/*") || pat.ends_with("\\*") {
                    return canon_res.starts_with(&canon_base) && canon_res != canon_base;
                }
                return canon_res == canon_base || canon_res.starts_with(&canon_base);
            }
            return flm_config::match_command_pattern(pat, res_trimmed);
        }
        let pat_path = std::path::Path::new(pat);
        if pat_path.is_absolute() || pat.starts_with("~/") || pat == "~" {
            let Ok(canon_pat) =
                flm_config::security::try_resolve_path_preserving_nonexistent(pat_path)
            else {
                return false;
            };
            let res_path = if std::path::Path::new(res_trimmed).is_absolute()
                || res_trimmed.starts_with("~/")
                || res_trimmed == "~"
            {
                std::path::PathBuf::from(res_trimmed)
            } else if let Some(ref ws) = resolved_ws {
                ws.join(res_trimmed)
            } else {
                std::path::PathBuf::from(res_trimmed)
            };
            let Ok(canon_res) =
                flm_config::security::try_resolve_path_preserving_nonexistent(&res_path)
            else {
                return false;
            };
            return canon_res == canon_pat || canon_res.starts_with(&canon_pat);
        }
        res_trimmed == pat
    }
}

/// Manages conversation-scoped permission grants.
///
/// Allows remembering user approvals for `(ToolName, Permission)` pairs for the
/// duration of a conversation. Granting [`Permission::Dangerous`] is explicitly
/// forbidden to prevent persistent privilege escalation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationGrants {
    grants: HashMap<ConversationId, HashSet<(ToolName, Permission)>>,
}

impl ConversationGrants {
    /// Creates an empty grant set.
    #[must_use]
    pub fn new() -> Self {
        Self {
            grants: HashMap::new(),
        }
    }

    /// Grants a permission for a specific tool within a conversation.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyError::DangerousCannotBeGranted`] if `permission` is [`Permission::Dangerous`].
    pub fn grant(
        &mut self,
        conversation_id: ConversationId,
        tool: ToolName,
        permission: Permission,
    ) -> Result<bool, PolicyError> {
        if permission.is_dangerous() {
            return Err(PolicyError::DangerousCannotBeGranted(permission));
        }
        let entry = self.grants.entry(conversation_id).or_default();
        Ok(entry.insert((tool, permission)))
    }

    /// Grants a permission for a specific tool within a conversation, including `Permission::Dangerous`
    /// when explicitly granted by the user via an interactive session grant (`AllowForSession`).
    pub fn grant_session_explicit(
        &mut self,
        conversation_id: ConversationId,
        tool: ToolName,
        permission: Permission,
    ) -> bool {
        let entry = self.grants.entry(conversation_id).or_default();
        entry.insert((tool, permission))
    }

    /// Checks whether a specific tool and permission has been granted in a conversation.
    #[must_use]
    pub fn has_grant(
        &self,
        conversation_id: &ConversationId,
        tool: &ToolName,
        permission: Permission,
    ) -> bool {
        self.grants
            .get(conversation_id)
            .is_some_and(|set| set.contains(&(tool.clone(), permission)))
    }

    /// Revokes a specific grant in a conversation.
    pub fn revoke(
        &mut self,
        conversation_id: &ConversationId,
        tool: &ToolName,
        permission: Permission,
    ) -> bool {
        if let Some(set) = self.grants.get_mut(conversation_id) {
            let removed = set.remove(&(tool.clone(), permission));
            if set.is_empty() {
                let removed_entry = self.grants.remove(conversation_id);
                debug_assert!(removed_entry.is_some());
            }
            removed
        } else {
            false
        }
    }

    /// Clears all grants for a given conversation.
    pub fn clear_conversation(&mut self, conversation_id: &ConversationId) -> bool {
        self.grants.remove(conversation_id).is_some()
    }

    /// Clears all conversation grants entirely.
    pub fn clear_all(&mut self) {
        self.grants.clear();
    }

    /// Returns `true` if there are no grants stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.grants.is_empty()
    }

    /// Returns the total number of conversations with active grants.
    #[must_use]
    pub fn conversation_count(&self) -> usize {
        self.grants.len()
    }
}

/// Configuration keys that are strictly immutable by agent tools across all execution modes.
///
/// Even when `[tools].allow_agent_config_edit = true` (which permits the agent to tune
/// `sampling.*`, `voice.*`, `routing.*`, `backends.*`, `session.compress_after_days`,
/// `ui.*`, `ext.*`, and to register **disabled (`enabled = false`)** MCP server definitions
/// via `mcp.import_json` or `mcp.servers.<id>`), the agent can **never** modify `[tools]`,
/// `[policy]`, `[execution]`, `[security]`, `mcp.enabled`, `mcp.servers.*.enabled`, or
/// `mcp.servers.*.tool_overrides.*` to grant itself or its Python/subagent sandboxes
/// additional tool rights or enable MCP servers (`L85.C.6`).
pub const AGENT_LOCKED_KEYS: &[&str] = &[
    "execution.*",
    "tools.*",
    "policy.*",
    "mcp.enabled",
    "mcp.servers.*.enabled",
    "mcp.servers.*.tool_overrides.*",
    "filesystem.denylist.*",
    "shell.deny_patterns",
    "network.blocked_domains",
    "security.*",
    "session.autoresume",
];

fn key_matches_locked_pattern(key: &str, pattern: &str) -> bool {
    if pattern.contains(".*.") {
        let pat_segs: Vec<&str> = pattern.split('.').collect();
        let key_segs: Vec<&str> = key.split('.').collect();
        if pat_segs.last() == Some(&"*") {
            if key_segs.len() < pat_segs.len() - 1 {
                return false;
            }
            for (i, &p) in pat_segs.iter().take(pat_segs.len() - 1).enumerate() {
                if p != "*" && key_segs.get(i).copied() != Some(p) {
                    return false;
                }
            }
            return true;
        }
        if key_segs.len() != pat_segs.len() {
            return false;
        }
        return pat_segs
            .iter()
            .zip(key_segs.iter())
            .all(|(&p, &k)| p == "*" || p == k);
    }
    if let Some(base) = pattern.strip_suffix(".*") {
        if key == base {
            return true;
        }
        if let Some(rest) = key.strip_prefix(base)
            && rest.starts_with('.')
        {
            return true;
        }
        return false;
    }
    if let Some(prefix) = pattern.strip_suffix('*') {
        return key.starts_with(prefix);
    }
    key == pattern
        || key
            .strip_prefix(pattern)
            .is_some_and(|r| r.starts_with('.'))
}

/// Returns `true` if `key` matches any pattern in [`AGENT_LOCKED_KEYS`].
#[must_use]
pub fn is_agent_locked_key(key: &str) -> bool {
    let key = key.trim();
    AGENT_LOCKED_KEYS
        .iter()
        .any(|&pattern| key_matches_locked_pattern(key, pattern))
}

const fn default_true() -> bool {
    true
}

fn default_max_tool_memory_bytes() -> usize {
    let mb = flm_config::DEFAULT_MAX_TOOL_MEMORY_MB;
    let bytes = mb.saturating_mul(flm_common::constants::MIB);
    match usize::try_from(bytes) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(%err, "converting default tool memory bytes to usize overflowed");
            usize::MAX
        }
    }
}

const fn default_max_python_suspensions() -> usize {
    flm_config::DEFAULT_MAX_PYTHON_SUSPENSIONS
}

/// Returns the stricter of a mode-imposed `floor` and an operator-`configured` decision.
///
/// Uses [`Decision`]'s derived ordering (`Approve < AskUser < Deny`), ensuring `[policy]` can only
/// tighten a mode's baseline, never loosen it (`L84.A.4`).
#[must_use]
pub fn tighten(floor: Decision, configured: Decision) -> Decision {
    floor.max(configured)
}

/// Security policy defining approval rules, overrides, and conversation grants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Policy {
    /// Permissions that are automatically approved without user interaction.
    pub auto_approve: HashSet<Permission>,
    /// Permissions that require explicit user confirmation.
    pub ask: HashSet<Permission>,
    /// Permissions that are strictly forbidden.
    pub deny: HashSet<Permission>,
    /// Per-tool overrides taking precedence over base permission classes.
    pub overrides: HashMap<ToolName, Decision>,
    /// Conversation-scoped grants.
    pub conversation_grants: ConversationGrants,
    /// Durable permission grant records loaded from `PermissionGrantStore` (`L73.E.1`).
    #[serde(default)]
    pub persisted_grants: Vec<PermissionGrantRecord>,
    /// Active workspace root for evaluating workspace-scoped grants (`L73.E.1`).
    #[serde(default)]
    pub active_workspace: Option<std::path::PathBuf>,
    /// Hard memory ceiling in bytes for any single tool execution (`python`, `shell`, `list_dir`).
    #[serde(default = "default_max_tool_memory_bytes")]
    pub max_tool_memory_bytes: usize,
    /// Maximum external tool-call suspensions permitted per embedded Python script execution (`L80.I.4`).
    #[serde(default = "default_max_python_suspensions")]
    pub max_python_suspensions: usize,
    /// Session execution mode (`Standard`, `Anonymous`, `Yolo`).
    #[serde(default)]
    pub execution_mode: flm_config::SessionExecutionMode,
    /// Whether agent self-configuration (`[tools].allow_agent_config_edit`) is enabled.
    #[serde(default = "default_true")]
    pub allow_agent_config_edit: bool,
    /// Optional skill-narrowed tool allowlist (`L79.A.2`). When `Some`, any tool not in the set is denied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill_allowed_tools: Option<HashSet<ToolName>>,
    /// Active multi-scope tool configuration (`[tools]`) inherited from `FlmConfig`.
    #[serde(default)]
    pub tools_config: flm_config::ToolsConfig,
    /// Per-subagent tool allowlist specified via `SpawnSubagentArgs::allowed_tools`.
    #[serde(default)]
    pub subagent_allowed_tools: HashSet<String>,
    /// Per-subagent tool denylist specified via `SpawnSubagentArgs::denied_tools`.
    #[serde(default)]
    pub subagent_denied_tools: HashSet<String>,
    /// Pattern-matched `[permissions.<tool>]` glob rule matrix (`L132.B.1`).
    #[serde(default)]
    pub permissions_matrix: flm_config::PermissionsMatrixConfig,
    /// Active declarative agent profile (`build`, `plan`, `explore`, `verify`, `compaction`, `L132.B.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_agent_profile: Option<flm_config::AgentProfileConfig>,
    /// First-class `[lsp]` configuration inherited from `FlmConfig` (`L132.B.1`).
    #[serde(default)]
    pub lsp_config: flm_config::LspConfig,
    /// First-class `[formatters]` configuration inherited from `FlmConfig` (`L132.B.1`).
    #[serde(default)]
    pub formatters_config: flm_config::FormattersConfig,
    /// Configured filesystem hard-denylist (`[filesystem.denylist]`) inherited from `FlmConfig`.
    #[serde(default)]
    pub filesystem_denylist: flm_config::FilesystemDenylistConfig,
    /// Hard lockdown flag set on [`Policy::strict()`] preventing `PlanReadOnly` `.flm/plans/*.md` carve-outs (`SEC-09`).
    #[serde(default)]
    pub strict_write_lockdown: bool,
}

impl Policy {
    /// Returns `true` if `path` matches any entry in `self.filesystem_denylist.paths` or the default hard denylist.
    #[must_use]
    pub fn is_path_hard_denied(&self, path: &std::path::Path) -> bool {
        let mut cfg = flm_config::FlmConfig::default();
        cfg.filesystem
            .denylist
            .clone_from(&self.filesystem_denylist);
        cfg.is_path_hard_denied(path) || flm_config::FlmConfig::default().is_path_hard_denied(path)
    }

    const fn decision_to_rule(dec: Decision) -> flm_config::PermissionRuleDecision {
        match dec {
            Decision::Approve => flm_config::PermissionRuleDecision::Allow,
            Decision::AskUser => flm_config::PermissionRuleDecision::Ask,
            Decision::Deny => flm_config::PermissionRuleDecision::Deny,
        }
    }

    fn tool_aliases_for_canonical(canon: &str) -> &'static [&'static str] {
        match canon {
            "bash" => &["bash", "shell"],
            "read" => &["read", "read_file", "fs_read"],
            "edit" => &["edit", "edit_file", "write", "write_file", "fs_write"],
            "webfetch" => &["webfetch", "http_fetch"],
            _ => &[],
        }
    }

    /// Evaluates the fine-grained `[permissions.<tool>]` rule matrix (`self.permissions_matrix`)
    /// for `tool_name` and `subject`.
    #[must_use]
    pub fn evaluate_permission_matrix(&self, tool_name: &str, subject: &str) -> Option<Decision> {
        self.permissions_matrix.evaluate(tool_name, subject)
    }

    /// Deterministically reconciles `self.overrides` (`[policy.tool_overrides]`) and
    /// `self.permissions_matrix` (`[permissions.<tool>]`) under `Deny > AskUser > Approve` (`Decision::max`).
    pub fn reconcile_overrides_and_permissions(&mut self) {
        let existing_overrides: Vec<(String, Decision)> = self
            .overrides
            .iter()
            .map(|(k, v)| (k.as_str().to_owned(), *v))
            .collect();

        for (tool_name, override_dec) in &existing_overrides {
            let canon = flm_config::PermissionsMatrixConfig::canonical_tool_key(tool_name);
            for &alias in Self::tool_aliases_for_canonical(&canon) {
                let alias_tool = ToolName::new(alias);
                if self.overrides.contains_key(&alias_tool) {
                    let merged = self
                        .overrides
                        .get(&alias_tool)
                        .copied()
                        .map_or(*override_dec, |prev| prev.max(*override_dec));
                    self.overrides.insert(alias_tool, merged);
                }
            }
            if let Some(rule_set) = self.permissions_matrix.tools.get_mut(&canon) {
                for rule_dec in rule_set.rules.values_mut() {
                    let merged = rule_dec.to_decision().max(*override_dec);
                    *rule_dec = Self::decision_to_rule(merged);
                }
            }
        }

        let wildcard_updates: Vec<(String, Decision, bool)> = self
            .permissions_matrix
            .tools
            .iter()
            .filter_map(|(canon_tool, rule_set)| {
                rule_set.rules.get("*").map(|w| {
                    (
                        canon_tool.clone(),
                        w.to_decision(),
                        rule_set.rules.len() == 1,
                    )
                })
            })
            .collect();

        for (canon_tool, wildcard_dec, single_wildcard_rule) in wildcard_updates {
            let aliases = Self::tool_aliases_for_canonical(&canon_tool);
            if aliases.is_empty() {
                let tname = ToolName::new(&canon_tool);
                if self.overrides.contains_key(&tname)
                    || single_wildcard_rule
                    || wildcard_dec == Decision::Deny
                {
                    let merged = self
                        .overrides
                        .get(&tname)
                        .copied()
                        .map_or(wildcard_dec, |prev| prev.max(wildcard_dec));
                    self.overrides.insert(tname, merged);
                }
            } else {
                let any_override = aliases
                    .iter()
                    .any(|&a| self.overrides.contains_key(&ToolName::new(a)));
                for &alias in aliases {
                    let tname = ToolName::new(alias);
                    if any_override || single_wildcard_rule || wildcard_dec == Decision::Deny {
                        let merged = self
                            .overrides
                            .get(&tname)
                            .copied()
                            .map_or(wildcard_dec, |prev| prev.max(wildcard_dec));
                        self.overrides.insert(tname, merged);
                    }
                }
            }
        }
    }

    /// Recomputes and applies live [`flm_config::FlmConfig`] updates to this [`Policy`] in-place (`L147.A.1`),
    /// preserving runtime conversation grants, durable permission grants, and active workspace root.
    pub fn apply_live_flm_config(&mut self, cfg: &flm_config::FlmConfig) {
        let mut merged_cfg = cfg.clone();
        merged_cfg.reconcile_policy_and_permissions();
        let mut refreshed = Self::from_flm_config(&merged_cfg);

        if merged_cfg.execution_mode() == flm_config::SessionExecutionMode::Standard
            && !merged_cfg.sandbox.allow_app_local_writes_in_standard
        {
            refreshed.set_permission_class(
                Permission::WriteLocal,
                tighten(Decision::AskUser, merged_cfg.policy.write_local),
            );
        }
        if merged_cfg.execution_mode() == flm_config::SessionExecutionMode::Anonymous
            && merged_cfg.sandbox.strict_ram_only_in_anonymous
        {
            refreshed.set_permission_class(Permission::WriteLocal, Decision::Deny);
            refreshed.set_permission_class(Permission::Dangerous, Decision::Deny);
        }

        if merged_cfg.filesystem.denylist != flm_config::FilesystemDenylistConfig::default() {
            for denied_path in &merged_cfg.filesystem.denylist.paths {
                let trimmed = denied_path.trim();
                if !trimmed.is_empty() {
                    let pat = format!("*{trimmed}*");
                    refreshed.permissions_matrix.set_rule(
                        "read",
                        pat.clone(),
                        flm_config::PermissionRuleDecision::Deny,
                    );
                    refreshed.permissions_matrix.set_rule(
                        "edit",
                        pat,
                        flm_config::PermissionRuleDecision::Deny,
                    );
                }
            }
        }

        for blocked_domain in &merged_cfg.network.blocked_domains {
            let trimmed = blocked_domain.trim();
            if !trimmed.is_empty() {
                refreshed.permissions_matrix.set_rule(
                    "webfetch",
                    format!("*{trimmed}*"),
                    flm_config::PermissionRuleDecision::Deny,
                );
            }
        }

        refreshed.reconcile_overrides_and_permissions();
        refreshed
            .conversation_grants
            .clone_from(&self.conversation_grants);
        refreshed
            .persisted_grants
            .clone_from(&self.persisted_grants);
        refreshed
            .active_workspace
            .clone_from(&self.active_workspace);
        if self.skill_allowed_tools.is_some() {
            refreshed
                .skill_allowed_tools
                .clone_from(&self.skill_allowed_tools);
        }
        *self = refreshed;
    }
}

mod policy_tail;
