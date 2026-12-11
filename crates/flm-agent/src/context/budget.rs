#![forbid(unsafe_code)]
//! Context budget equation and resource limits.

use serde::{Deserialize, Serialize};

use crate::names::{
    DEFAULT_CONTEXT_SAFETY_MARGIN, DEFAULT_RESERVED_COMPLETION_TOKENS,
    FALLBACK_CONTEXT_WINDOW_TOKENS,
};

/// Errors encountered during context planning and compaction.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum ContextError {
    /// Pinned system prompt and tool definitions exceed available context window before any history.
    #[error(
        "context exhausted: system prompt ({system_tokens} tokens) and {tool_count} tools ({tools_tokens} tokens) exceed available capacity ({available_tokens} tokens)"
    )]
    ContextExhausted {
        /// Tokens consumed by pinned system prompt.
        system_tokens: u32,
        /// Tokens consumed by registered tool specifications.
        tools_tokens: u32,
        /// Maximum usable token capacity after completion reservations.
        available_tokens: u32,
        /// Total number of active tools.
        tool_count: usize,
    },

    /// Compaction failed to reduce context below available budget.
    #[error("compaction failed to reduce context to budget: {0}")]
    CompactionFailed(String),
}

/// Configuration parameters for context budgeting and compaction triggers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextBudgetConfig {
    /// Total maximum model context window size in tokens (`B_ctx`).
    pub max_context_tokens: u32,
    /// Tokens reserved for generation completion (`max_tokens`).
    pub reserved_completion_tokens: u32,
    /// Safety buffer margin to prevent token boundary overflows.
    pub safety_margin: u32,
}

impl Default for ContextBudgetConfig {
    fn default() -> Self {
        Self {
            max_context_tokens: FALLBACK_CONTEXT_WINDOW_TOKENS,
            reserved_completion_tokens: DEFAULT_RESERVED_COMPLETION_TOKENS,
            safety_margin: DEFAULT_CONTEXT_SAFETY_MARGIN,
        }
    }
}

impl ContextBudgetConfig {
    /// Creates a new `ContextBudgetConfig`.
    #[must_use]
    pub const fn new(
        max_context_tokens: u32,
        reserved_completion_tokens: u32,
        safety_margin: u32,
    ) -> Self {
        Self {
            max_context_tokens,
            reserved_completion_tokens,
            safety_margin,
        }
    }

    /// Derives [`ContextBudgetConfig`] from [`crate::backend::BackendCaps`] (`L114.A.6`).
    #[must_use]
    pub fn from_backend_caps(
        caps: &crate::backend::BackendCaps,
        reserved_override: Option<u32>,
        safety_margin: u32,
    ) -> Self {
        let max_ctx = caps.max_context_length.get();
        let reserved = reserved_override.unwrap_or(1024).min(max_ctx.div_euclid(4));
        let clamped_margin = safety_margin.min(max_ctx.div_euclid(8).max(16));
        Self {
            max_context_tokens: max_ctx,
            reserved_completion_tokens: reserved,
            safety_margin: clamped_margin,
        }
    }

    /// Computes total reserved token capacity (`B_reserved = max_tokens + margin`).
    #[must_use]
    pub const fn reserved_tokens(&self) -> u32 {
        self.reserved_completion_tokens
            .saturating_add(self.safety_margin)
    }

    /// Computes usable available token capacity (`B_available = B_ctx - B_reserved`).
    #[must_use]
    pub const fn available_tokens(&self) -> u32 {
        self.max_context_tokens
            .saturating_sub(self.reserved_tokens())
    }

    /// Computes the per-token KV cache footprint in bytes for a GQA model
    /// (`num_layers * num_kv_heads * head_dim * 2 (K+V) * bytes_per_elem`).
    #[must_use]
    pub const fn compute_gqa_kv_bytes_per_token(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        bytes_per_elem: usize,
    ) -> usize {
        num_layers
            .saturating_mul(num_kv_heads)
            .saturating_mul(head_dim)
            .saturating_mul(2)
            .saturating_mul(bytes_per_elem)
    }

    /// Computes the per-token KV cache footprint in bytes for an MLA model
    /// (`num_mla_layers * latent_cache_dim * bytes_per_elem`).
    #[must_use]
    pub const fn compute_mla_kv_bytes_per_token(
        num_mla_layers: usize,
        latent_cache_dim: usize,
        bytes_per_elem: usize,
    ) -> usize {
        num_mla_layers
            .saturating_mul(latent_cache_dim)
            .saturating_mul(bytes_per_elem)
    }

    /// Clamps `max_context_tokens` to the maximum sequence length that fits in `available_kv_vram_bytes`.
    ///
    /// Rounds down to a multiple of `1,024` tokens (with a floor of `1,024` tokens) given
    /// `kv_bytes_per_token`. This ensures Stage 1–3 context compaction triggers *before* the
    /// geometric/linear GPU KV cache growth (`ensure_device_capacity`) can exceed physical unified
    /// memory on Android/iOS.
    #[must_use]
    pub fn with_hardware_kv_cap(
        mut self,
        available_kv_vram_bytes: u64,
        kv_bytes_per_token: usize,
    ) -> Self {
        const KV_CACHE_TOKEN_ALIGNMENT: u64 = 1024;
        if available_kv_vram_bytes > 0
            && let Some(max_tokens_by_vram) =
                available_kv_vram_bytes.checked_div(kv_bytes_per_token as u64)
        {
            let aligned_blocks = max_tokens_by_vram.div_euclid(KV_CACHE_TOKEN_ALIGNMENT);
            let aligned_tokens = aligned_blocks
                .saturating_mul(KV_CACHE_TOKEN_ALIGNMENT)
                .max(KV_CACHE_TOKEN_ALIGNMENT);
            let capped_u32 = match u32::try_from(aligned_tokens.min(u64::from(u32::MAX))).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            };
            self.max_context_tokens = self.max_context_tokens.min(capped_u32);
        }
        self
    }
}

/// Detailed itemized token usage breakdown across context components.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextBudgetBreakdown {
    /// Tokens consumed by pinned system instructions.
    pub system_tokens: u32,
    /// Tokens consumed by tool specifications and schemas.
    pub tools_tokens: u32,
    /// Tokens consumed by rolling conversation summary.
    pub summary_tokens: u32,
    /// Tokens consumed by active conversation history messages.
    pub history_tokens: u32,
    /// Total tokens currently used (`B_used`).
    pub total_used_tokens: u32,
    /// Usable available token capacity (`B_available`).
    pub available_tokens: u32,
    /// Model total context limit (`B_ctx`).
    pub max_context_tokens: u32,
}

impl ContextBudgetBreakdown {
    /// Returns true if current token usage exceeds available capacity (`B_used > B_available`).
    #[must_use]
    pub const fn exceeds_budget(&self) -> bool {
        self.total_used_tokens > self.available_tokens
    }

    /// Returns the overflow deficit in tokens if exceeding budget.
    #[must_use]
    pub const fn overflow_tokens(&self) -> u32 {
        self.total_used_tokens.saturating_sub(self.available_tokens)
    }
}

/// Default percentage of `available_tokens` at which proactive auto-compaction triggers (`85%`).
pub const DEFAULT_AUTO_COMPACT_TRIGGER_PCT: u8 = 85;

/// User-tunable compaction policy controlling when and how context compression executes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionPolicyConfig {
    /// Percentage (`50..=100`) of `available_tokens` at which auto-compaction triggers.
    pub auto_compact_trigger_pct: u8,
    /// Number of most recent user turns preserved verbatim during rolling turn summarization.
    pub preserved_recent_turns: usize,
    /// Minimum byte length of an unbookmarked tool output before Stage-2 elision replaces it.
    pub min_elided_tool_result_bytes: usize,
    /// Whether Stage-1 compaction strips historical `<think>` / `ContentPart::Reasoning` blocks.
    pub strip_historical_reasoning: bool,
    /// Whether Stage-2 compaction elides large unbookmarked `ContentPart::ToolResult` payloads.
    pub elide_unbookmarked_tool_results: bool,
    /// Whether Stage-3 compaction preserves salient constraint prompts (`must`, `never`, etc.).
    pub preserve_salient_user_prompts: bool,
}

impl Default for CompactionPolicyConfig {
    fn default() -> Self {
        Self {
            auto_compact_trigger_pct: DEFAULT_AUTO_COMPACT_TRIGGER_PCT,
            preserved_recent_turns: 2,
            min_elided_tool_result_bytes: 32,
            strip_historical_reasoning: true,
            elide_unbookmarked_tool_results: true,
            preserve_salient_user_prompts: true,
        }
    }
}

impl CompactionPolicyConfig {
    /// Computes the proactive token threshold at which auto-compaction triggers for `available_tokens`.
    #[must_use]
    pub const fn trigger_threshold_tokens(&self, available_tokens: u32) -> u32 {
        let pct = if self.auto_compact_trigger_pct < 50 {
            50_u32
        } else if self.auto_compact_trigger_pct > 100 {
            100_u32
        } else {
            self.auto_compact_trigger_pct as u32
        };
        let q = available_tokens.div_euclid(100);
        let r = available_tokens % 100;
        q.saturating_mul(pct)
            .saturating_add(r.saturating_mul(pct).div_euclid(100))
    }
}

/// Strategy selected for an on-demand context compaction invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CompactionStageMode {
    /// Runs enabled compaction stages (`Reasoning -> Tool Outputs -> Rolling Summary`) until under target.
    #[default]
    SmartAuto,
    /// Stage 1 only: strips historical `<think>` / `ContentPart::Reasoning` blocks while keeping all turns and tool outputs intact.
    StripReasoningOnly,
    /// Stages 1 + 2: strips historical reasoning and elides unbookmarked tool outputs exceeding `min_bytes`.
    ElideToolOutputs {
        /// Minimum byte threshold above which unbookmarked tool outputs are elided.
        min_bytes: usize,
    },
    /// Full Stages 1 + 2 + 3: summarizes older turns into `<conversation_summary>` while keeping `keep_recent_turns` verbatim.
    SummarizeHistory {
        /// Number of recent user turns to keep verbatim.
        keep_recent_turns: usize,
        /// Optional user focus topic to emphasize in the rolling summary header.
        custom_focus: Option<String>,
    },
}

impl CompactionStageMode {
    /// Resolves a mode from user command arguments (e.g. `"reasoning"`, `"tools"`, `"summarize"`).
    #[must_use]
    pub fn from_mode_and_args(mode_str: &str, extra_args: &[&str]) -> Self {
        match mode_str.trim().to_lowercase().as_str() {
            "reasoning" | "think" | "strip_reasoning_only" => Self::StripReasoningOnly,
            "tools" | "elide" | "elide_tool_outputs" => {
                let min_bytes = extra_args
                    .first()
                    .and_then(|s| match s.parse::<usize>() {
                        Ok(v) => Some(v),
                        Err(err) => {
                            tracing::debug!(error = %err, arg = *s, "invalid min_bytes in compaction mode");
                            None
                        }
                    })
                    .unwrap_or(crate::context::planner::MIN_ELIDED_TOOL_RESULT_BYTES);
                Self::ElideToolOutputs { min_bytes }
            }
            "summarize" | "summary" | "summarize_history" => {
                let keep_recent_turns = extra_args
                    .first()
                    .and_then(|s| match s.parse::<usize>() {
                        Ok(v) => Some(v),
                        Err(err) => {
                            tracing::debug!(error = %err, arg = *s, "invalid keep_recent_turns in compaction mode");
                            None
                        }
                    })
                    .unwrap_or(crate::context::planner::DEFAULT_PRESERVED_RECENT_TURNS);
                let custom_focus = if let Some(tail) = extra_args.get(1..)
                    && !tail.is_empty()
                {
                    let combined = tail.join(" ");
                    let trimmed = combined.trim();
                    (!trimmed.is_empty()).then(|| trimmed.to_owned())
                } else {
                    None
                };
                Self::SummarizeHistory {
                    keep_recent_turns,
                    custom_focus,
                }
            }
            _ => Self::SmartAuto,
        }
    }
}

/// Canonical metadata descriptor for an on-demand context compaction mode (`L77.3`, `L78.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionModeDescriptor {
    /// Machine identifier (e.g. `"smart_auto"`).
    pub id: &'static str,
    /// Human-readable title displayed in action chips and UI cards.
    pub title: &'static str,
    /// Detailed subtitle summarizing the strategy.
    pub subtitle: &'static str,
    /// Canonical slash command syntax (e.g. `"/compact auto"`).
    pub slash_command: &'static str,
    /// Concise description of the stage mechanics.
    pub description: &'static str,
}

/// Canonical list of all supported compaction modes matching the Rust backend SSOT.
pub const ALL_COMPACTION_MODE_DESCRIPTORS: &[CompactionModeDescriptor] = &[
    CompactionModeDescriptor {
        id: "smart_auto",
        title: "Smart Auto-Compress",
        subtitle: "Strip thinking -> elide unbookmarked tool outputs -> summarize older turns",
        slash_command: "/compact auto",
        description: "Runs enabled compaction stages until under target budget",
    },
    CompactionModeDescriptor {
        id: "strip_reasoning_only",
        title: "Strip Thinking (<think>) Only",
        subtitle: "Reclaim historical reasoning tokens without modifying turns or tool outputs",
        slash_command: "/compact reasoning",
        description: "Stage 1 only: strips historical reasoning traces while keeping turns and tool outputs intact",
    },
    CompactionModeDescriptor {
        id: "elide_tool_outputs",
        title: "Elide Large Tool Outputs",
        subtitle: "Replace unbookmarked tool outputs above byte threshold with compact stubs",
        slash_command: "/compact tools",
        description: "Stages 1 + 2: strips reasoning and elides unbookmarked tool outputs exceeding threshold",
    },
    CompactionModeDescriptor {
        id: "summarize_history",
        title: "Roll Turns into Summary",
        subtitle: "Condense older turns into <conversation_summary> while preserving salient prompts",
        slash_command: "/compact summarize",
        description: "Full stages: summarizes older turns into rolling summary while keeping recent turns verbatim",
    },
];

/// Canonical subcommands for `/compact`.
pub const ALL_COMPACTION_SUBCOMMANDS: &[&str] = &["auto", "reasoning", "tools", "summarize"];

/// Request options for on-demand context compression (`/compact` or UI "Compress Now").
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct OnDemandCompactionOptions {
    /// Selected compaction mode.
    pub mode: CompactionStageMode,
    /// Optional target utilization percentage (`10..=95`) of `available_tokens` to compact down to.
    pub target_utilization_pct: Option<u8>,
}

/// Token and byte footprint of an individual item (e.g., a single Tool schema or Skill definition).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextItemTokenUsage {
    /// Canonical item identifier (e.g. tool name `python` or skill name `git_workflow`).
    pub name: String,
    /// Category label (`"tool"`, `"skill_index"`, `"skill_loaded"`, `"memory"`).
    pub category: String,
    /// Estimated token count consumed by this item.
    pub tokens: u32,
    /// UTF-8 byte length of the serialized schema/content.
    pub bytes: usize,
    /// Whether this item resides in the `Zone 0` static prefix pinned in `RadixKvCache`.
    pub cached_in_zone0: bool,
}

/// Token footprint of a single message/turn in the active conversation trajectory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextTurnTokenUsage {
    /// Message ID in the conversation tree.
    pub message_id: String,
    /// Role label (`"system"`, `"user"`, `"assistant"`, `"tool"`).
    pub role: String,
    /// Total tokens consumed by this message.
    pub total_tokens: u32,
    /// Dialogue/text tokens (excluding reasoning and tool outputs).
    pub text_tokens: u32,
    /// Historical `<think>` / reasoning tokens inside this message (reclaimable in Stage 1).
    pub reasoning_tokens: u32,
    /// Tool call + tool result tokens inside this message (reclaimable in Stage 2).
    pub tool_tokens: u32,
    /// UTF-8 byte footprint of this message across all content parts.
    #[serde(default)]
    pub bytes: usize,
    /// Whether any tool call in this message is protected by a user bookmark.
    pub is_bookmarked: bool,
    /// Short single-line preview of the message content.
    pub preview: String,
}

/// On-demand drilldown payload for a single inspected context zone, tool, skill, or turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextDrilldownDetail {
    /// Target identifier (e.g. `"system"`, `"tools"`, `"skills"`, `"code_review"`, `"bash"`).
    pub target: String,
    /// Human-readable title.
    pub title: String,
    /// Prompt zone badge (`Zone 0 Pinned KV`, `Zone 1 Semi-Static`, `Zone 2 Dynamic`).
    pub zone_badge: String,
    /// Measured token count for this target.
    pub tokens: u32,
    /// UTF-8 byte size for this target.
    pub bytes: usize,
    /// Content syntax kind (`"markdown"` or `"json"`).
    pub syntax: String,
    /// Raw text/Markdown/JSON payload resolved on demand for inspection.
    pub body: String,
}

/// Deep-dive itemized context inspection report across all 3 prompt zones (`Zone 0`, `Zone 1`, `Zone 2`),
/// including `t = 0` baseline overhead before any user message is sent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextInspectorReport {
    /// Tokens consumed by core system instructions (`Zone 0a`).
    pub system_instructions_tokens: u32,
    /// UTF-8 byte length of core system instructions (`Zone 0a`).
    #[serde(default)]
    pub system_instructions_bytes: usize,
    /// Tokens consumed by active tool definitions and JSON schemas (`Zone 0b`).
    pub tools_tokens: u32,
    /// UTF-8 byte length of active tool definitions and JSON schemas (`Zone 0b`).
    #[serde(default)]
    pub tools_bytes: usize,
    /// Tokens consumed by discovered skill catalog metadata (`Zone 0c` index).
    #[serde(default)]
    pub skills_index_tokens: u32,
    /// UTF-8 byte length of discovered skill catalog metadata (`Zone 0c` index).
    #[serde(default)]
    pub skills_index_bytes: usize,
    /// Tokens consumed by loaded `SKILL.md` instruction bodies (`Zone 0c` loaded).
    #[serde(default)]
    pub skills_loaded_tokens: u32,
    /// UTF-8 byte length of loaded `SKILL.md` instruction bodies (`Zone 0c` loaded).
    #[serde(default)]
    pub skills_loaded_bytes: usize,
    /// Total tokens consumed by discovered skill metadata and loaded `SKILL.md` bodies (`Zone 0c`).
    pub skills_tokens: u32,
    /// Total UTF-8 byte length of discovered skill metadata and loaded `SKILL.md` bodies (`Zone 0c`).
    #[serde(default)]
    pub skills_bytes: usize,
    /// Tokens consumed by pinned memories, bookmarks, and workspace context (`Zone 1a`).
    pub memories_and_workspace_tokens: u32,
    /// UTF-8 byte length of pinned memories, bookmarks, and workspace context (`Zone 1a`).
    #[serde(default)]
    pub memories_and_workspace_bytes: usize,
    /// Baseline tokens (`Zone 0a + Zone 0b + Zone 0c + Zone 1a`) present even at `t = 0` (0 turns).
    pub baseline_tokens: u32,
    /// Baseline UTF-8 bytes (`Zone 0a + Zone 0b + Zone 0c + Zone 1a`) present even at `t = 0`.
    #[serde(default)]
    pub baseline_bytes: usize,
    /// Tokens consumed by the rolling compaction summary (`Zone 1b`).
    pub summary_tokens: u32,
    /// UTF-8 byte length of the rolling compaction summary (`Zone 1b`).
    #[serde(default)]
    pub summary_bytes: usize,
    /// Tokens consumed by user prompts in `Zone 2` (`Role::User`).
    #[serde(default)]
    pub user_prompts_tokens: u32,
    /// UTF-8 byte length of user prompts in `Zone 2` (`Role::User`).
    #[serde(default)]
    pub user_prompts_bytes: usize,
    /// Tokens consumed by assistant prose responses in `Zone 2` (`Role::Assistant` text).
    #[serde(default)]
    pub assistant_responses_tokens: u32,
    /// UTF-8 byte length of assistant prose responses in `Zone 2` (`Role::Assistant` text).
    #[serde(default)]
    pub assistant_responses_bytes: usize,
    /// Tokens consumed by historical `<think>` / reasoning traces (`Zone 2`, Stage-1 reclaimable).
    pub reasoning_tokens: u32,
    /// UTF-8 byte length of historical `<think>` / reasoning traces (`Zone 2`).
    #[serde(default)]
    pub reasoning_bytes: usize,
    /// Tokens consumed by assistant `ContentPart::ToolCall` invocations (`Zone 2`).
    #[serde(default)]
    pub tool_calls_tokens: u32,
    /// UTF-8 byte length of assistant `ContentPart::ToolCall` invocations (`Zone 2`).
    #[serde(default)]
    pub tool_calls_bytes: usize,
    /// Tokens consumed by `ContentPart::ToolResult` payloads (`Zone 2`, Stage-2 reclaimable).
    pub tool_results_tokens: u32,
    /// UTF-8 byte length of `ContentPart::ToolResult` payloads (`Zone 2`).
    #[serde(default)]
    pub tool_results_bytes: usize,
    /// Combined tokens consumed by user prompts, assistant prose, and tool calls (`Zone 2`).
    pub dialogue_tokens: u32,
    /// Combined UTF-8 byte length of user prompts, assistant prose, and tool calls (`Zone 2`).
    #[serde(default)]
    pub dialogue_bytes: usize,
    /// Total tokens currently used (`B_used = baseline + summary + reasoning + tool_results + dialogue`).
    pub total_used_tokens: u32,
    /// Total UTF-8 bytes currently used across all active zones (`Zone 0 + Zone 1 + Zone 2`).
    #[serde(default)]
    pub total_used_bytes: usize,
    /// Remaining free token headroom before reaching `available_tokens` (`B_available - B_used`).
    #[serde(default)]
    pub free_tokens: u32,
    /// Tokens that can be immediately reclaimed by on-demand compaction (`reasoning + elidable_tool_results + evictable_turns`).
    pub reclaimable_tokens: u32,
    /// Reserved completion + safety margin tokens (`B_reserved`).
    pub reserved_tokens: u32,
    /// Usable available token capacity (`B_available = B_ctx - B_reserved`).
    pub available_tokens: u32,
    /// Model maximum context window (`B_ctx`).
    pub max_context_tokens: u32,
    /// Active compaction tuning configuration.
    pub compaction_policy: CompactionPolicyConfig,
    /// Per-tool token footprint sorted descending by token count.
    pub per_tool_usage: Vec<ContextItemTokenUsage>,
    /// Per-skill token footprint sorted descending by token count.
    pub per_skill_usage: Vec<ContextItemTokenUsage>,
    /// Per-message/turn token footprint in chronological order.
    pub per_turn_usage: Vec<ContextTurnTokenUsage>,
}

impl ContextInspectorReport {
    /// Returns the percentage (`0.0..=100.0`) of the total context window (`max_context_tokens`) currently used.
    #[must_use]
    // NOLINT: percentage clamped to 0.0..=100.0 fits in f32
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped 0.0..=100.0 percentage fits in f32"
    )]
    pub fn utilization_pct(&self) -> f32 {
        if self.max_context_tokens == 0 {
            return 0.0;
        }
        ((f64::from(self.total_used_tokens) / f64::from(self.max_context_tokens)) * 100.0)
            .clamp(0.0, 100.0) as f32
    }

    /// Returns the baseline percentage (`0.0..=100.0`) of `max_context_tokens` consumed at `t = 0`.
    #[must_use]
    // NOLINT: percentage clamped to 0.0..=100.0 fits in f32
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped 0.0..=100.0 percentage fits in f32"
    )]
    pub fn baseline_pct(&self) -> f32 {
        if self.max_context_tokens == 0 {
            return 0.0;
        }
        ((f64::from(self.baseline_tokens) / f64::from(self.max_context_tokens)) * 100.0)
            .clamp(0.0, 100.0) as f32
    }
}
