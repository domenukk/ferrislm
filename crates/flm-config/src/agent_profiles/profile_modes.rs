#![forbid(unsafe_code)]
//! Strongly-typed isolation, persistent memory scope, and reasoning effort enums
//! for declarative agent profiles, skills, and slash commands.

use serde::{Deserialize, Serialize};

/// Workspace isolation mode for delegated subagents (`.claude/agents/*.md` `isolation: worktree` parity).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum AgentIsolationMode {
    /// Share the parent workspace directory.
    #[default]
    None,
    /// Execute inside an isolated Git/Jujutsu worktree checkout.
    Worktree,
}

impl AgentIsolationMode {
    /// Canonical `snake_case` wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Worktree => "worktree",
        }
    }

    /// Parses an isolation token (`none`, `worktree`).
    #[must_use]
    pub fn parse_token(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "shared" | "inherit" => Some(Self::None),
            "worktree" | "isolated" => Some(Self::Worktree),
            _ => None,
        }
    }
}

/// Persistent memory scope for a declarative subagent (`.claude/agents/*.md` `memory:` parity).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum AgentMemoryScope {
    /// No dedicated agent memory directory.
    #[default]
    None,
    /// User-global persistent agent memory (`~/.flm/agent-memory/<agent>/`).
    User,
    /// Project-scoped persistent agent memory (`.flm/agent-memory/<agent>/`).
    Project,
    /// Local untracked agent memory (`.flm/agent-memory-local/<agent>/`).
    Local,
}

impl AgentMemoryScope {
    /// Canonical `snake_case` wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::User => "user",
            Self::Project => "project",
            Self::Local => "local",
        }
    }

    /// Parses a memory scope token (`none`, `user`, `project`, `local`).
    #[must_use]
    pub fn parse_token(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Some(Self::None),
            "user" | "global" => Some(Self::User),
            "project" | "workspace" => Some(Self::Project),
            "local" => Some(Self::Local),
            _ => None,
        }
    }
}

/// Unified reasoning effort level (`/effort [low|medium|high|max]` & skill/agent frontmatter `effort:`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffortLevel {
    /// Minimal reasoning tokens for fast turns.
    Low,
    /// Balanced reasoning budget (default).
    #[default]
    Medium,
    /// Deep reasoning budget for complex tasks.
    High,
    /// Maximum reasoning budget for hard architectural/debugging problems.
    Max,
}

impl ReasoningEffortLevel {
    /// Canonical `snake_case` wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Max => "max",
        }
    }

    /// Recommended default thinking token budget for this effort tier.
    #[must_use]
    pub const fn default_thinking_budget(self) -> u32 {
        match self {
            Self::Low => 1_024,
            Self::Medium => 4_096,
            Self::High => 16_384,
            Self::Max => 32_768,
        }
    }

    /// Parses an effort level token (`low`, `medium`, `high`, `max`).
    #[must_use]
    pub fn parse_token(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" | "min" | "fast" => Some(Self::Low),
            "medium" | "med" | "default" | "balanced" => Some(Self::Medium),
            "high" | "deep" => Some(Self::High),
            "max" | "ultra" => Some(Self::Max),
            _ => None,
        }
    }
}
