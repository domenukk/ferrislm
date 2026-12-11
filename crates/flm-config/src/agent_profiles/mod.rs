#![forbid(unsafe_code)]
//! Declarative agent profiles (`[agents.<name>]`), pattern-matched tool permission matrix
//! (`[permissions.<tool>]`), and first-class `[lsp]` & `[formatters]` configuration (`L132.A.1`, `L132.B.1`).
use std::{collections::BTreeMap, fmt, path::Path, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{
    error::ConfigError,
    schema::{Decision, SessionExecutionMode},
};
pub mod profile_modes;
pub use profile_modes::{AgentIsolationMode, AgentMemoryScope, ReasoningEffortLevel};

/// Operational role of a declarative agent profile (`[agents.<name>]`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum AgentProfileMode {
    /// Primary top-level interactive agent (`build`, `plan`).
    #[default]
    Primary,
    /// Specialized delegated subagent (`explore`, `verify`).
    Subagent,
    /// Usable as either primary agent or subagent.
    All,
    /// Internal/background system specialist (`compaction`).
    Hidden,
}
impl AgentProfileMode {
    /// Returns the canonical `snake_case` name of this mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Primary => "primary",
            Self::Subagent => "subagent",
            Self::All => "all",
            Self::Hidden => "hidden",
        }
    }
}
impl fmt::Display for AgentProfileMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
impl FromStr for AgentProfileMode {
    type Err = ConfigError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "primary" => Ok(Self::Primary),
            "subagent" | "sub-agent" => Ok(Self::Subagent),
            "all" | "both" => Ok(Self::All),
            "hidden" | "internal" | "system" => Ok(Self::Hidden),
            other => Err(ConfigError::InvalidValue {
                key: "agents.<name>.mode".to_owned(),
                value: other.to_owned(),
                expected: "one of: primary, subagent, all, hidden".to_owned(),
            }),
        }
    }
}
/// Decision value in `[permissions.<tool>]` glob tables (`allow`, `ask`, `deny`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PermissionRuleDecision {
    /// Automatically approve matching tool invocations.
    Allow,
    /// Prompt the user for interactive confirmation (`[y/n/a]`).
    Ask,
    /// Immediately reject matching tool invocations.
    Deny,
}
impl PermissionRuleDecision {
    /// Static string identifier (`"allow"`, `"ask"`, `"deny"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Ask => "ask",
            Self::Deny => "deny",
        }
    }
    /// Maps this permission rule decision to the runtime [`Decision`] enum.
    #[must_use]
    pub const fn to_decision(self) -> Decision {
        match self {
            Self::Allow => Decision::Approve,
            Self::Ask => Decision::AskUser,
            Self::Deny => Decision::Deny,
        }
    }
    /// Maps a runtime [`Decision`] to a [`PermissionRuleDecision`].
    #[must_use]
    pub const fn from_decision(decision: Decision) -> Self {
        match decision {
            Decision::Approve => Self::Allow,
            Decision::AskUser => Self::Ask,
            Decision::Deny => Self::Deny,
        }
    }
}
impl fmt::Display for PermissionRuleDecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
impl FromStr for PermissionRuleDecision {
    type Err = ConfigError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "allow" | "approve" | "approved" | "auto" => Ok(Self::Allow),
            "ask" | "ask_user" | "prompt" | "confirm" => Ok(Self::Ask),
            "deny" | "denied" | "block" | "forbid" => Ok(Self::Deny),
            other => Err(ConfigError::InvalidValue {
                key: "permissions".to_owned(),
                value: other.to_owned(),
                expected: "one of: allow, ask, deny".to_owned(),
            }),
        }
    }
}
impl Serialize for PermissionRuleDecision {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}
impl<'de> Deserialize<'de> for PermissionRuleDecision {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::from_str(&raw).map_err(serde::de::Error::custom)
    }
}
/// Glob pattern map for a single tool (`[permissions.<tool>]`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ToolPermissionRules {
    /// Mapping from glob pattern (e.g. `"cargo test*"`, `"git push*"`, `"rm -rf *"`) to decision.
    pub rules: BTreeMap<String, PermissionRuleDecision>,
}
impl ToolPermissionRules {
    /// Returns `true` when no pattern rules are configured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }
    /// Inserts or updates a glob rule.
    pub fn insert(&mut self, pattern: impl Into<String>, decision: PermissionRuleDecision) {
        let pat = pattern.into().trim().to_owned();
        if !pat.is_empty() {
            self.rules.insert(pat, decision);
        }
    }
    /// Evaluates `input` against all configured glob rules for this tool.
    ///
    /// Precedence rules:
    /// 1. Any matching `Deny` rule wins unconditionally (`Decision::Deny`).
    /// 2. Among remaining matches, the highest specificity (longest non-wildcard pattern) wins;
    ///    ties resolve conservatively (`Ask` over `Allow`).
    #[must_use]
    pub fn evaluate(&self, input: &str) -> Option<PermissionRuleDecision> {
        if self.rules.is_empty() {
            return None;
        }
        let segments = split_command_segments(input);
        let has_unsafe_shell_meta = input.chars().any(|c| matches!(c, '`' | '>' | '<' | '\0'))
            || input.contains("$(")
            || input.contains("${");
        let mut best_match: Option<(usize, PermissionRuleDecision)> = None;
        for (pattern, &decision) in &self.rules {
            let trimmed_pat = pattern.trim();
            let matches_rule = match decision {
                PermissionRuleDecision::Deny | PermissionRuleDecision::Ask => {
                    glob_match(trimmed_pat, input)
                        || segments.iter().any(|seg| glob_match(trimmed_pat, seg))
                }
                PermissionRuleDecision::Allow => {
                    if trimmed_pat == "*" {
                        true
                    } else if has_unsafe_shell_meta {
                        false
                    } else if segments.len() <= 1 {
                        !crate::schema::contains_shell_chaining_or_redirection(input)
                            && glob_match(trimmed_pat, input.trim())
                    } else {
                        segments.iter().all(|seg| {
                            !crate::schema::contains_shell_chaining_or_redirection(seg)
                                && self.segment_matches_any_allow_rule(seg)
                        }) && segments.iter().any(|seg| glob_match(trimmed_pat, seg))
                    }
                }
            };
            if matches_rule {
                if decision == PermissionRuleDecision::Deny {
                    return Some(PermissionRuleDecision::Deny);
                }
                let specificity = pattern.chars().filter(|&c| c != '*' && c != '?').count();
                match best_match {
                    None => best_match = Some((specificity, decision)),
                    Some((best_spec, best_dec)) => {
                        if specificity > best_spec
                            || (specificity == best_spec && decision > best_dec)
                        {
                            best_match = Some((specificity, decision));
                        }
                    }
                }
            }
        }
        best_match.map(|(_, d)| d)
    }

    fn segment_matches_any_allow_rule(&self, segment: &str) -> bool {
        self.rules.iter().any(|(pat, &dec)| {
            dec == PermissionRuleDecision::Allow && glob_match(pat.trim(), segment)
        })
    }
}
impl Serialize for ToolPermissionRules {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.rules.serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for ToolPermissionRules {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum RawRules {
            Single(String),
            Map(BTreeMap<String, PermissionRuleDecision>),
        }
        match RawRules::deserialize(deserializer)? {
            RawRules::Single(raw_decision) => {
                let decision = PermissionRuleDecision::from_str(&raw_decision)
                    .map_err(serde::de::Error::custom)?;
                let mut rules = BTreeMap::new();
                rules.insert("*".to_owned(), decision);
                Ok(Self { rules })
            }
            RawRules::Map(rules) => Ok(Self { rules }),
        }
    }
}
/// Pattern-matched tool permission matrix (`[permissions.<tool>]`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PermissionsMatrixConfig {
    /// Per-tool pattern rule tables keyed by canonical or alias tool name (`shell`, `bash`, `edit_file`, etc.).
    pub tools: BTreeMap<String, ToolPermissionRules>,
}
impl PermissionsMatrixConfig {
    /// Returns the canonical tool key for `tool_name` (normalizing aliases like `"bash"` -> `"shell"`).
    #[must_use]
    pub fn canonical_tool_key(tool_name: &str) -> String {
        match tool_name.trim() {
            "bash" | "exec_shell" => "shell".to_owned(),
            "edit" | "multiedit" => "edit_file".to_owned(),
            "write" => "write_file".to_owned(),
            "read" => "read_file".to_owned(),
            other => other.to_owned(),
        }
    }
    /// Returns `true` if no tool permission rules are configured.
    #[must_use]
    pub fn is_default(&self) -> bool {
        self.tools.is_empty() || self.tools.values().all(ToolPermissionRules::is_empty)
    }
    /// Sets a glob pattern rule for `tool_name`.
    pub fn set_rule(
        &mut self,
        tool_name: &str,
        pattern: impl Into<String>,
        decision: PermissionRuleDecision,
    ) {
        let key = tool_name.trim().to_owned();
        if !key.is_empty() {
            self.tools.entry(key).or_default().insert(pattern, decision);
        }
    }
    /// Evaluates the permission matrix for `(tool_name, input)`, checking both exact tool name,
    /// common tool aliases (`shell` <-> `bash`, `edit_file` <-> `edit`, `write_file` <-> `write`,
    /// `read_file` <-> `read`), and the wildcard `"*"` tool entry.
    #[must_use]
    pub fn evaluate(&self, tool_name: &str, input: &str) -> Option<Decision> {
        self.evaluate_rule_decision(tool_name, input)
            .map(PermissionRuleDecision::to_decision)
    }
    /// Evaluates the [`PermissionRuleDecision`] for `(tool_name, input)`.
    #[must_use]
    pub fn evaluate_rule_decision(
        &self,
        tool_name: &str,
        input: &str,
    ) -> Option<PermissionRuleDecision> {
        let candidates = tool_alias_candidates(tool_name);
        let mut decisions = Vec::new();
        for cand in candidates {
            if let Some(rules) = self.tools.get(cand)
                && let Some(dec) = rules.evaluate(input)
            {
                if dec == PermissionRuleDecision::Deny {
                    return Some(PermissionRuleDecision::Deny);
                }
                decisions.push(dec);
            }
        }
        if let Some(wildcard_rules) = self.tools.get("*")
            && let Some(dec) = wildcard_rules.evaluate(input)
        {
            if dec == PermissionRuleDecision::Deny {
                return Some(PermissionRuleDecision::Deny);
            }
            decisions.push(dec);
        }
        decisions.into_iter().max()
    }
}
fn tool_alias_candidates(tool_name: &str) -> Vec<&str> {
    match tool_name.trim() {
        "shell" => vec!["shell", "bash", "exec_shell"],
        "bash" => vec!["bash", "shell", "exec_shell"],
        "edit_file" => vec!["edit_file", "edit", "multiedit"],
        "edit" => vec!["edit", "edit_file", "multiedit"],
        "write_file" => vec!["write_file", "write"],
        "write" => vec!["write", "write_file"],
        "read_file" => vec!["read_file", "read"],
        "read" => vec!["read", "read_file"],
        other => vec![other],
    }
}
fn split_command_segments(input: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for line in input.lines() {
        for part in line.split([';', '|']) {
            for sub in part.split("&&") {
                for item in sub.split("||") {
                    let trimmed = item.trim();
                    if !trimmed.is_empty() {
                        out.push(trimmed);
                    }
                }
            }
        }
    }
    if out.is_empty() {
        out.push(input.trim());
    }
    out
}
pub mod glob;
pub use glob::{EcosystemSourceKind, InstructionDocument, glob_match};
/// Declarative configuration for a single named agent profile (`[agents.<name>]` or `.flm/agents/<name>.md`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentProfileConfig {
    /// Profile identifier (`build`, `plan`, `explore`, `verify`, `compaction`, or custom).
    #[serde(default)]
    pub name: String,
    /// Human-readable description of when and how this profile is used.
    #[serde(default)]
    pub description: String,
    /// Operational mode (`primary`, `subagent`, `all`, `hidden`).
    #[serde(default)]
    pub mode: AgentProfileMode,
    /// Optional model ID or model tier override (e.g. `edge0-35b` or an explicit cloud model ID).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Optional sampling temperature override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Optional nucleus sampling `top_p` override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Optional thinking token budget (`thinking_budget`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    /// Optional maximum output token limit per generation turn (`max_tokens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Optional maximum agent loop steps per turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
    /// Optional session execution mode floor (`standard`, `plan_read_only`, `anonymous`, `yolo`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_mode: Option<SessionExecutionMode>,
    /// Whether source file mutation tools (`write_file`, `edit_file`, `multiedit`, `apply_patch`) are permitted.
    #[serde(default = "default_true")]
    pub allow_file_mutations: bool,
    /// Explicit tool allowlist (empty means all non-denied tools are allowed).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    /// Explicit tool denylist (always takes precedence over `allowed_tools`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub denied_tools: Vec<String>,
    /// Profile-specific `[permissions.<tool>]` overrides.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub permissions: BTreeMap<String, ToolPermissionRules>,
    /// Optional custom system prompt body loaded from `[agents.<name>].system_prompt` or `.flm/agents/<name>.md`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Provenance path if loaded from a Markdown agent file (`.flm/agents/*.md`, `.claude/agents/*.md`, `.opencode/agent/*.md`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    /// Optional workspace isolation mode (`none` or `worktree`) for delegated subagents.
    #[serde(default)]
    pub isolation: AgentIsolationMode,
    /// Optional persistent memory scope (`none`, `user`, `project`, `local`).
    #[serde(default)]
    pub memory_scope: AgentMemoryScope,
    /// When `true`, delegated runs using this profile default to background execution.
    #[serde(default)]
    pub background: bool,
    /// Optional reasoning effort override (`low`, `medium`, `high`, `max`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffortLevel>,
}
const fn default_true() -> bool {
    true
}
pub mod plan_artifact;
pub use plan_artifact::{
    PLAN_ARTIFACT_EXTENSION, PLAN_ARTIFACTS_DIR_PREFIX, PLAN_ARTIFACTS_SUBPATH_MARKER,
    is_plan_artifact_mutation_tool, is_plan_artifact_path, is_plan_artifact_path_in_workspace,
};
const PLAN_PROFILE_NAME: &str = "plan";

impl Eq for AgentProfileConfig {}
impl AgentProfileConfig {
    /// Evaluates whether `tool_name` is permitted under this agent profile.
    #[must_use]
    pub fn evaluate_tool_access(
        &self,
        tool_name: &str,
        is_file_mutation: bool,
        input: Option<&str>,
    ) -> Option<Decision> {
        self.evaluate_tool_access_in_workspace(tool_name, is_file_mutation, input, None)
    }

    /// Evaluates whether `tool_name` is permitted under this agent profile, confining
    /// `.flm/plans/<session>.md` exceptions in `PlanReadOnly` mode to `workspace_root` (`SEC-08`).
    #[must_use]
    pub fn evaluate_tool_access_in_workspace(
        &self,
        tool_name: &str,
        is_file_mutation: bool,
        input: Option<&str>,
        workspace_root: Option<&Path>,
    ) -> Option<Decision> {
        let clean = tool_name.trim();
        let profile_matrix_decision = input.and_then(|inp| {
            let matrix = PermissionsMatrixConfig {
                tools: self.permissions.clone(),
            };
            matrix.evaluate(clean, inp)
        });
        if profile_matrix_decision == Some(Decision::Deny) {
            return Some(Decision::Deny);
        }
        if self.name == PLAN_PROFILE_NAME
            && (is_file_mutation || is_plan_artifact_mutation_tool(clean))
        {
            let allowed_plan_artifact = is_plan_artifact_mutation_tool(clean)
                && input.is_some_and(|inp| match workspace_root {
                    Some(ws) => is_plan_artifact_path_in_workspace(ws, inp),
                    None => is_plan_artifact_path(inp),
                });
            if allowed_plan_artifact {
                return Some(profile_matrix_decision.unwrap_or(Decision::Approve));
            }
            return Some(Decision::Deny);
        }
        if self.denied_tools.iter().any(|d| d == clean) {
            return Some(Decision::Deny);
        }
        if !self.allowed_tools.is_empty() && !self.allowed_tools.iter().any(|a| a == clean) {
            return Some(Decision::Deny);
        }
        if is_file_mutation && !self.allow_file_mutations {
            return Some(Decision::Deny);
        }
        profile_matrix_decision
    }
}
/// Custom slash command discovered from `.claude/commands/*.md`, `.opencode/command/*.md`, or `.flm/commands/*.md`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomCommandConfig {
    /// Command trigger name (without leading `/`).
    pub name: String,
    /// Short summary displayed in `/` autocomplete popup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional target agent profile to execute this command under (`build`, `plan`, `verify`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// Optional model override for this command.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Prompt expansion template.
    pub template: String,
    /// Source file path on disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
}
/// Collection of declarative `[agents.<name>]` profiles and discovered custom commands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentsConfig {
    /// Map of profile name (`build`, `plan`, `explore`, `verify`, `compaction`, or custom) to profile config.
    pub profiles: BTreeMap<String, AgentProfileConfig>,
    /// Discovered custom slash commands from `.flm/commands/*.md`, `.claude/commands/*.md`, `.opencode/command/*.md`.
    pub commands: BTreeMap<String, CustomCommandConfig>,
}
impl Default for AgentsConfig {
    fn default() -> Self {
        Self {
            profiles: Self::builtin_profiles(),
            commands: BTreeMap::new(),
        }
    }
}
impl AgentsConfig {
    /// Returns the 5 normative built-in agent profiles (`build`, `plan`, `explore`, `verify`, `compaction`).
    #[must_use]
    pub fn builtin_profiles() -> BTreeMap<String, AgentProfileConfig> {
        let mut map = BTreeMap::new();
        for profile in [
            Self::builtin_build_profile(),
            Self::builtin_plan_profile(),
            Self::builtin_explore_profile(),
            Self::builtin_verify_profile(),
            Self::builtin_compaction_profile(),
        ] {
            map.insert(profile.name.clone(), profile);
        }
        map
    }

    fn builtin_build_profile() -> AgentProfileConfig {
        AgentProfileConfig {
            name: "build".to_owned(),
            description:
                "Full-capability software engineering agent with file editing, shell, and verification tools."
                    .to_owned(),
            mode: AgentProfileMode::Primary,
            model: None,
            temperature: None,
            top_p: None,
            thinking_budget: None,
            max_tokens: None,
            max_steps: None,
            execution_mode: Some(SessionExecutionMode::Standard),
            allow_file_mutations: true,
            allowed_tools: Vec::new(),
            denied_tools: Vec::new(),
            permissions: BTreeMap::new(),
            system_prompt: None,
            source_path: None,
            isolation: AgentIsolationMode::None,
            memory_scope: AgentMemoryScope::None,
            background: false,
            effort: None,
        }
    }

    fn to_tool_set(tools: &[&str]) -> Vec<String> {
        tools.iter().map(|s| (*s).to_owned()).collect()
    }

    const MUTATION_AND_SHELL_DENIED: &[&str] = &[
        "write_file",
        "edit_file",
        "multiedit",
        "apply_patch",
        "delete_file",
        "shell",
        "bash",
    ];

    fn builtin_plan_profile() -> AgentProfileConfig {
        const ALLOWED: &[&str] = &[
            "read_file",
            "file_read",
            "list_dir",
            "glob",
            "grep",
            "search_files",
            "find_files",
            "codesearch",
            "lsp",
            "lsp_diagnostics",
            "web_search",
            "read_observation",
            "todo_write",
            "todowrite",
            "todoread",
            "plan_write",
            "plan_enter",
            "plan_exit",
            "batch",
            "ask_question",
            "discover_tools",
        ];
        AgentProfileConfig {
            name: "plan".to_owned(),
            description:
                "Read-only exploration and architectural planning agent; denies source file mutations."
                    .to_owned(),
            mode: AgentProfileMode::Primary,
            model: None,
            temperature: None,
            top_p: None,
            thinking_budget: None,
            max_tokens: None,
            max_steps: None,
            execution_mode: Some(SessionExecutionMode::PlanReadOnly),
            allow_file_mutations: false,
            allowed_tools: Self::to_tool_set(ALLOWED),
            denied_tools: Self::to_tool_set(Self::MUTATION_AND_SHELL_DENIED),
            permissions: BTreeMap::new(),
            system_prompt: None,
            source_path: None,
            isolation: AgentIsolationMode::None,
            memory_scope: AgentMemoryScope::None,
            background: false,
            effort: None,
        }
    }

    fn builtin_explore_profile() -> AgentProfileConfig {
        const ALLOWED: &[&str] = &[
            "read_file",
            "list_dir",
            "glob",
            "grep",
            "codesearch",
            "lsp",
            "lsp_diagnostics",
            "read_observation",
        ];
        AgentProfileConfig {
            name: "explore".to_owned(),
            description: "Fast read-only codebase search and navigation subagent.".to_owned(),
            mode: AgentProfileMode::Subagent,
            model: None,
            temperature: Some(0.0),
            top_p: None,
            thinking_budget: None,
            max_tokens: None,
            max_steps: Some(25),
            execution_mode: Some(SessionExecutionMode::PlanReadOnly),
            allow_file_mutations: false,
            allowed_tools: Self::to_tool_set(ALLOWED),
            denied_tools: Self::to_tool_set(Self::MUTATION_AND_SHELL_DENIED),
            permissions: BTreeMap::new(),
            system_prompt: None,
            source_path: None,
            isolation: AgentIsolationMode::None,
            memory_scope: AgentMemoryScope::None,
            background: false,
            effort: None,
        }
    }

    fn builtin_verify_profile() -> AgentProfileConfig {
        const ALLOWED: &[&str] = &[
            "read_file",
            "list_dir",
            "glob",
            "grep",
            "codesearch",
            "lsp",
            "lsp_diagnostics",
            "shell",
            "bash",
            "read_observation",
        ];
        const DENIED: &[&str] = &[
            "write_file",
            "edit_file",
            "multiedit",
            "apply_patch",
            "delete_file",
        ];
        AgentProfileConfig {
            name: "verify".to_owned(),
            description: "Test execution, build verification, and lint/diagnostics subagent."
                .to_owned(),
            mode: AgentProfileMode::Subagent,
            model: None,
            temperature: Some(0.0),
            top_p: None,
            thinking_budget: None,
            max_tokens: None,
            max_steps: Some(30),
            execution_mode: Some(SessionExecutionMode::Standard),
            allow_file_mutations: false,
            allowed_tools: Self::to_tool_set(ALLOWED),
            denied_tools: Self::to_tool_set(DENIED),
            permissions: BTreeMap::new(),
            system_prompt: None,
            source_path: None,
            isolation: AgentIsolationMode::None,
            memory_scope: AgentMemoryScope::None,
            background: false,
            effort: None,
        }
    }

    fn builtin_compaction_profile() -> AgentProfileConfig {
        AgentProfileConfig {
            name: "compaction".to_owned(),
            description: "Context window summarization and trajectory compaction specialist."
                .to_owned(),
            mode: AgentProfileMode::Hidden,
            model: None,
            temperature: Some(0.0),
            top_p: None,
            thinking_budget: None,
            max_tokens: None,
            max_steps: Some(4),
            execution_mode: Some(SessionExecutionMode::PlanReadOnly),
            allow_file_mutations: false,
            allowed_tools: Self::to_tool_set(&["read_file", "read_observation"]),
            denied_tools: Self::to_tool_set(Self::MUTATION_AND_SHELL_DENIED),
            permissions: BTreeMap::new(),
            system_prompt: None,
            source_path: None,
            isolation: AgentIsolationMode::None,
            memory_scope: AgentMemoryScope::None,
            background: false,
            effort: None,
        }
    }
    /// Returns `true` if `self` matches the built-in default profiles and has no custom commands.
    #[must_use]
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }
    /// Retrieves a profile by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&AgentProfileConfig> {
        self.profiles.get(name.trim())
    }
    /// Inserts or overlays a profile onto existing/built-in profile defaults.
    pub fn upsert_profile(&mut self, mut incoming: AgentProfileConfig) {
        let key = incoming.name.trim().to_owned();
        if key.is_empty() {
            return;
        }
        if let Some(existing) = self.profiles.get_mut(&key) {
            if !incoming.description.is_empty() {
                existing.description = incoming.description;
            }
            if incoming.mode != AgentProfileMode::Primary
                || key != "explore" && key != "verify" && key != "compaction"
            {
                existing.mode = incoming.mode;
            }
            if incoming.model.is_some() {
                existing.model = incoming.model;
            }
            if incoming.temperature.is_some() {
                existing.temperature = incoming.temperature;
            }
            if incoming.top_p.is_some() {
                existing.top_p = incoming.top_p;
            }
            if incoming.thinking_budget.is_some() {
                existing.thinking_budget = incoming.thinking_budget;
            }
            if incoming.max_tokens.is_some() {
                existing.max_tokens = incoming.max_tokens;
            }
            if incoming.max_steps.is_some() {
                existing.max_steps = incoming.max_steps;
            }
            if incoming.execution_mode.is_some() {
                existing.execution_mode = incoming.execution_mode;
            }
            if key != "plan" && key != "explore" && key != "verify" && key != "compaction" {
                existing.allow_file_mutations = incoming.allow_file_mutations;
            } else if !incoming.allow_file_mutations {
                existing.allow_file_mutations = false;
            }
            if !incoming.allowed_tools.is_empty() {
                existing.allowed_tools = incoming.allowed_tools;
            }
            if !incoming.denied_tools.is_empty() {
                existing.denied_tools = incoming.denied_tools;
            }
            for (tool, rules) in incoming.permissions {
                let entry = existing.permissions.entry(tool).or_default();
                for (pat, dec) in rules.rules {
                    entry.insert(pat, dec);
                }
            }
            if incoming.system_prompt.is_some() {
                existing.system_prompt = incoming.system_prompt;
            }
            if incoming.source_path.is_some() {
                existing.source_path = incoming.source_path;
            }
            if incoming.isolation != AgentIsolationMode::None {
                existing.isolation = incoming.isolation;
            }
            if incoming.memory_scope != AgentMemoryScope::None {
                existing.memory_scope = incoming.memory_scope;
            }
            if incoming.background {
                existing.background = true;
            }
            if incoming.effort.is_some() {
                existing.effort = incoming.effort;
            }
        } else {
            incoming.name.clone_from(&key);
            self.profiles.insert(key, incoming);
        }
    }
}
#[derive(Debug, Clone, Default, Deserialize)]
struct PartialAgentProfile {
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    mode: Option<AgentProfileMode>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    thinking_budget: Option<u32>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    max_steps: Option<u32>,
    #[serde(default)]
    execution_mode: Option<SessionExecutionMode>,
    #[serde(default)]
    allow_file_mutations: Option<bool>,
    #[serde(default)]
    allowed_tools: Option<Vec<String>>,
    #[serde(default)]
    denied_tools: Option<Vec<String>>,
    #[serde(default)]
    permissions: BTreeMap<String, ToolPermissionRules>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    source_path: Option<String>,
    #[serde(default)]
    isolation: Option<AgentIsolationMode>,
    #[serde(default)]
    memory_scope: Option<AgentMemoryScope>,
    #[serde(default)]
    background: Option<bool>,
    #[serde(default)]
    effort: Option<ReasoningEffortLevel>,
}
impl Serialize for AgentsConfig {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.profiles.serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for AgentsConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw: BTreeMap<String, PartialAgentProfile> = BTreeMap::deserialize(deserializer)?;
        let mut cfg = Self::default();
        for (name, partial) in raw {
            let mut profile =
                cfg.profiles
                    .get(&name)
                    .cloned()
                    .unwrap_or_else(|| AgentProfileConfig {
                        name: name.clone(),
                        description: format!("Custom agent profile '{name}'."),
                        mode: AgentProfileMode::All,
                        model: None,
                        temperature: None,
                        top_p: None,
                        thinking_budget: None,
                        max_tokens: None,
                        max_steps: None,
                        execution_mode: Some(SessionExecutionMode::Standard),
                        allow_file_mutations: true,
                        allowed_tools: Vec::new(),
                        denied_tools: Vec::new(),
                        permissions: BTreeMap::new(),
                        system_prompt: None,
                        source_path: None,
                        isolation: AgentIsolationMode::None,
                        memory_scope: AgentMemoryScope::None,
                        background: false,
                        effort: None,
                    });
            profile.name.clone_from(&name);
            if let Some(desc) = partial.description {
                profile.description = desc;
            }
            if let Some(mode) = partial.mode {
                profile.mode = mode;
            }
            if let Some(model) = partial.model {
                profile.model = Some(model);
            }
            if let Some(temp) = partial.temperature {
                profile.temperature = Some(temp);
            }
            if let Some(top_p) = partial.top_p {
                profile.top_p = Some(top_p);
            }
            if let Some(budget) = partial.thinking_budget {
                profile.thinking_budget = Some(budget);
            }
            if let Some(max_tok) = partial.max_tokens {
                profile.max_tokens = Some(max_tok);
            }
            if let Some(steps) = partial.max_steps {
                profile.max_steps = Some(steps);
            }
            if let Some(exec_mode) = partial.execution_mode {
                profile.execution_mode = Some(exec_mode);
            }
            if let Some(allow_mut) = partial.allow_file_mutations {
                profile.allow_file_mutations = allow_mut;
            }
            if let Some(allowed) = partial.allowed_tools {
                profile.allowed_tools = allowed;
            }
            if let Some(denied) = partial.denied_tools {
                profile.denied_tools = denied;
            }
            for (tool, rules) in partial.permissions {
                let entry = profile.permissions.entry(tool).or_default();
                for (pat, dec) in rules.rules {
                    entry.insert(pat, dec);
                }
            }
            if let Some(prompt) = partial.system_prompt {
                profile.system_prompt = Some(prompt);
            }
            if let Some(src) = partial.source_path {
                profile.source_path = Some(src);
            }
            if let Some(iso) = partial.isolation {
                profile.isolation = iso;
            }
            if let Some(mem) = partial.memory_scope {
                profile.memory_scope = mem;
            }
            if let Some(bg) = partial.background {
                profile.background = bg;
            }
            if let Some(eff) = partial.effort {
                profile.effort = Some(eff);
            }
            cfg.profiles.insert(name, profile);
        }
        Ok(cfg)
    }
}
/// Configuration for a language server under `[lsp]` (`L132.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspServerConfig {
    /// Executable command (e.g. `"rust-analyzer"`, `"pyright-langserver"`).
    pub command: String,
    /// Command-line arguments passed to the LSP server.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// File extensions handled by this server (without leading dot, e.g. `["rs"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extensions: Vec<String>,
    /// Environment variables passed to the server process.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Optional LSP `initializationOptions` payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initialization_options: Option<serde_json::Value>,
    /// Whether this language server is disabled.
    #[serde(default)]
    pub disabled: bool,
}
/// First-class `[lsp]` section in `FlmConfig` (`L132.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspConfig {
    /// Global toggle for LSP diagnostics integration.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Request timeout in milliseconds (default: `10_000`).
    #[serde(default = "default_lsp_timeout_ms")]
    pub timeout_ms: u64,
    /// Per-language LSP server configurations (`[lsp.servers.<id>]` or `[lsp.<id>]`).
    #[serde(default = "LspConfig::builtin_servers", flatten)]
    pub servers: BTreeMap<String, LspServerConfig>,
}
const fn default_lsp_timeout_ms() -> u64 {
    10_000
}
impl Default for LspConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            timeout_ms: default_lsp_timeout_ms(),
            servers: Self::builtin_servers(),
        }
    }
}
impl LspConfig {
    /// Built-in default LSP server definitions.
    #[must_use]
    pub fn builtin_servers() -> BTreeMap<String, LspServerConfig> {
        let srv = |id: &str, cmd: &str, args: &[&str], exts: &[&str]| {
            (
                id.to_owned(),
                LspServerConfig {
                    command: cmd.to_owned(),
                    args: args.iter().map(|s| (*s).to_owned()).collect(),
                    extensions: exts.iter().map(|s| (*s).to_owned()).collect(),
                    env: BTreeMap::new(),
                    initialization_options: None,
                    disabled: false,
                },
            )
        };
        BTreeMap::from([
            srv("rust-analyzer", "rust-analyzer", &[], &["rs"]),
            srv(
                "pyright",
                "pyright-langserver",
                &["--stdio"],
                &["py", "pyi"],
            ),
            srv(
                "typescript",
                "typescript-language-server",
                &["--stdio"],
                &["ts", "tsx", "js", "jsx"],
            ),
            srv("gopls", "gopls", &[], &["go"]),
            srv(
                "dart",
                "dart",
                &["language-server", "--protocol=lsp"],
                &["dart"],
            ),
        ])
    }
    /// Returns `true` if `[lsp]` matches built-in defaults.
    #[must_use]
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }
    /// Resolves the active LSP server for a file extension (e.g. `"rs"`).
    #[must_use]
    pub fn server_for_extension(&self, ext: &str) -> Option<(&str, &LspServerConfig)> {
        if !self.enabled {
            return None;
        }
        let clean = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        for (id, srv) in &self.servers {
            if !srv.disabled
                && srv
                    .extensions
                    .iter()
                    .any(|e| e.eq_ignore_ascii_case(&clean))
            {
                return Some((id.as_str(), srv));
            }
        }
        None
    }
    /// Resolves the active LSP server for a file path.
    #[must_use]
    pub fn server_for_path(&self, path: &Path) -> Option<(&str, &LspServerConfig)> {
        let ext = path.extension()?.to_str()?;
        self.server_for_extension(ext)
    }
}
/// Configuration for a post-edit code formatter under `[formatters]` (`L132.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatterRuleConfig {
    /// Executable command (e.g. `"rustfmt"`, `"ruff"`, `"prettier"`).
    pub command: String,
    /// Arguments passed to the formatter command.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// File extensions formatted by this rule (without leading dot, e.g. `["rs"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extensions: Vec<String>,
    /// Environment variables passed to the formatter process.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Whether this formatter rule is disabled.
    #[serde(default)]
    pub disabled: bool,
}
/// First-class `[formatters]` section in `FlmConfig` (`L132.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattersConfig {
    /// Global toggle for automatic code formatting.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Whether to run formatters automatically after `edit_file` / `write_file` / `apply_patch`.
    #[serde(default = "default_true")]
    pub format_on_edit: bool,
    /// Timeout per formatter execution in milliseconds (default: `5_000`).
    #[serde(default = "default_formatter_timeout_ms")]
    pub timeout_ms: u64,
    /// Per-language formatter rules (`[formatters.<id>]`).
    #[serde(default = "FormattersConfig::builtin_rules", flatten)]
    pub rules: BTreeMap<String, FormatterRuleConfig>,
}
const fn default_formatter_timeout_ms() -> u64 {
    5_000
}
impl Default for FormattersConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            format_on_edit: true,
            timeout_ms: default_formatter_timeout_ms(),
            rules: Self::builtin_rules(),
        }
    }
}
impl FormattersConfig {
    /// Built-in default formatter rules.
    #[must_use]
    pub fn builtin_rules() -> BTreeMap<String, FormatterRuleConfig> {
        let rule = |id: &str, cmd: &str, args: &[&str], exts: &[&str]| {
            (
                id.to_owned(),
                FormatterRuleConfig {
                    command: cmd.to_owned(),
                    args: args.iter().map(|s| (*s).to_owned()).collect(),
                    extensions: exts.iter().map(|s| (*s).to_owned()).collect(),
                    env: BTreeMap::new(),
                    disabled: false,
                },
            )
        };
        BTreeMap::from([
            rule("rustfmt", "rustfmt", &["--edition", "2024"], &["rs"]),
            rule("ruff", "ruff", &["format"], &["py", "pyi"]),
            rule(
                "prettier",
                "prettier",
                &["--write"],
                &["ts", "tsx", "js", "jsx", "json", "md", "yaml", "yml"],
            ),
            rule("gofmt", "gofmt", &["-w"], &["go"]),
            rule("dart", "dart", &["format"], &["dart"]),
        ])
    }
    /// Returns `true` if `[formatters]` matches built-in defaults.
    #[must_use]
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }
    /// Resolves the active formatter rule for a file extension (e.g. `"rs"`).
    #[must_use]
    pub fn formatter_for_extension(&self, ext: &str) -> Option<(&str, &FormatterRuleConfig)> {
        if !self.enabled {
            return None;
        }
        let clean = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        for (id, rule) in &self.rules {
            if !rule.disabled
                && rule
                    .extensions
                    .iter()
                    .any(|e| e.eq_ignore_ascii_case(&clean))
            {
                return Some((id.as_str(), rule));
            }
        }
        None
    }
    /// Resolves the active formatter rule for a file path.
    #[must_use]
    pub fn formatter_for_path(&self, path: &Path) -> Option<(&str, &FormatterRuleConfig)> {
        let ext = path.extension()?.to_str()?;
        self.formatter_for_extension(ext)
    }
}
