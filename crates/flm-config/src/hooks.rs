#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

/// Identifies the hook event being matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum HookEventName {
    /// Session start
    SessionStart,
    /// User prompt submit
    UserPromptSubmit,
    /// Pre model request
    PreModelRequest,
    /// Post model response
    PostModelResponse,
    /// Pre tool use
    PreToolUse,
    /// Post tool use
    PostToolUse,
    /// Post tool use failure
    PostToolUseFailure,
    /// Permission request
    PermissionRequest,
    /// Instructions loaded
    InstructionsLoaded,
    /// Subagent start
    SubagentStart,
    /// Subagent stop
    SubagentStop,
    /// Worktree created
    WorktreeCreate,
    /// Worktree removed
    WorktreeRemove,
    /// Configuration changed
    ConfigChange,
    /// Turn end
    TurnEnd,
    /// Pre compact
    PreCompact,
    /// Notification
    Notification,
    /// Stop
    Stop,
    /// Session end
    SessionEnd,
}

/// Matches a hook based on criteria.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[derive(Default)]
pub struct HookMatcherConfig {
    /// Tool to match
    #[serde(default)]
    pub tool: Option<String>,
    /// Path pattern to match
    #[serde(default)]
    pub path_glob: Option<String>,
    /// Permission level to match
    #[serde(default)]
    pub permission_level: Option<String>,
    /// Subagent role to match
    #[serde(default)]
    pub subagent_role: Option<String>,
}

/// Kind of hook to run.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookKindConfig {
    /// Run a command hook
    Command {
        /// Command to run
        command: String,
    },
    /// POST lifecycle payload to an HTTP webhook endpoint (`Claude Code` HTTP hook parity).
    Http {
        /// Target HTTP/HTTPS URL (SSRF-checked before dispatch).
        url: String,
        /// Optional static HTTP headers (`(name, value)` pairs, deterministic order for hashing).
        #[serde(default)]
        headers: Vec<(String, String)>,
        /// Allowlist of environment variable names permitted for `${VAR}` header interpolation.
        #[serde(default)]
        allowed_env_vars: Vec<String>,
    },
    /// Ask a prompt model hook
    Prompt {
        /// Prompt file name or inline evaluation rubric
        prompt: String,
        /// Optional fast-model override for prompt evaluation.
        #[serde(default)]
        model: Option<String>,
    },
    /// Spawn a multi-turn read-only verifier subagent hook (`Claude Code` agent hook parity).
    Agent {
        /// Verification instructions for the hook subagent.
        prompt: String,
        /// Optional model override for the verifier subagent.
        #[serde(default)]
        model: Option<String>,
        /// Maximum subagent tool steps (defaults to `8`).
        #[serde(default)]
        max_steps: Option<u32>,
    },
    /// Fire a builtin rust hook
    Builtin {
        /// Builtin hook name
        name: String,
    },
}

/// Policy for what to do if a hook errors on evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum HookErrorPolicy {
    /// Turn fails entirely
    #[default]
    FailTurn,
    /// Ask user what to do
    Ask,
    /// Skip the hook and proceed (must be configured explicitly)
    Skip,
}

/// The entire configuration block for a hook in the agent config.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookConfig {
    /// Event name
    pub event: HookEventName,
    /// Criteria matchers
    #[serde(default)]
    pub matcher: HookMatcherConfig,
    /// The hook kind config
    pub kind: HookKindConfig,
    /// Timeout
    #[serde(default)]
    pub timeout: Option<String>,
    /// On error policy
    #[serde(default)]
    pub on_error: HookErrorPolicy,
}

/// What makes two hook definitions "the same hook" across configuration scopes.
type HookIdentity<'a> = (&'a HookEventName, &'a HookMatcherConfig, &'a HookKindConfig);

impl HookConfig {
    const fn identity(&self) -> HookIdentity<'_> {
        (&self.event, &self.matcher, &self.kind)
    }

    /// Merge hook definitions from `scopes`, ordered lowest precedence first.
    ///
    /// A hook in a later scope replaces an earlier definition with the same
    /// event, matcher and kind; hooks keep the position at which they were
    /// first defined, so the result is deterministic. Final dispatch ordering
    /// (by [`HookEventName`] and source) is applied by the hook engine.
    #[must_use]
    pub fn resolve_scopes(scopes: &[&[Self]]) -> Vec<Self> {
        let mut position_of: HashMap<HookIdentity<'_>, usize> = HashMap::new();
        let mut by_position: BTreeMap<usize, Self> = BTreeMap::new();
        for (position, hook) in scopes.iter().flat_map(|scope| scope.iter()).enumerate() {
            let slot = *position_of.entry(hook.identity()).or_insert(position);
            by_position.insert(slot, hook.clone());
        }
        by_position.into_values().collect()
    }
}
