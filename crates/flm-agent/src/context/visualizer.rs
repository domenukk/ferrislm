#![forbid(unsafe_code)]
//! Pure-Rust context budget visualization engine (`ContextVisualization`, `ContextCategoryKind`, `ContextSegmentSlice`).
//!
//! Shared across CLI (`/context`, `flm chat`, `flm agent`) and UI (`flm-chat` / `flm-ffi`).
//! Renders proportional Unicode/ANSI stacked context bars, 12-category token & percentage breakdowns
//! across `Zone 0` (Static KV Prefix), `Zone 1` (Semi-Static Memories & Rolling Summary), and
//! `Zone 2` (Dynamic Turn Trajectory: User Prompts, Assistant Responses, `<think>` Reasoning,
//! Tool Calls, and Tool Results), plus actionable `/compact` stage simulations.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::context::budget::{ContextDrilldownDetail, ContextInspectorReport};

/// Canonical default bar width (in terminal columns) for stacked context visualizations.
pub const DEFAULT_CONTEXT_BAR_WIDTH: usize = 40;

const BYTES_PER_KIB: usize = 1024;
const BYTES_PER_MIB: usize = 1024 * 1024;

/// Formats a UTF-8 byte count into a compact human-readable label (`"512 B"`, `"1.4 KiB"`, `"2.1 MiB"`).
#[must_use]
pub fn format_bytes_compact(bytes: usize) -> String {
    if bytes < BYTES_PER_KIB {
        format!("{bytes} B")
    } else if bytes < BYTES_PER_MIB {
        let tenths =
            (bytes.saturating_mul(10) + BYTES_PER_KIB.div_euclid(2)).div_euclid(BYTES_PER_KIB);
        format!("{}.{} KiB", tenths.div_euclid(10), tenths % 10)
    } else {
        let hundredths =
            (bytes.saturating_mul(100) + BYTES_PER_MIB.div_euclid(2)).div_euclid(BYTES_PER_MIB);
        format!("{}.{:02} MiB", hundredths.div_euclid(100), hundredths % 100)
    }
}

/// Strongly-typed context budget category across `Zone 0`, `Zone 1`, `Zone 2`, and capacity reserves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextCategoryKind {
    /// `Zone 0a`: Pinned system instructions and behavioral rules.
    SystemPrompt,
    /// `Zone 0b`: Registered tool declarations and JSON schemas.
    ToolDeclarations,
    /// `Zone 0c`: Discovered skill catalog index (`name`, `description`, `allowed_tools`).
    SkillsIndex,
    /// `Zone 0c`: Active loaded `SKILL.md` instruction bodies.
    SkillsLoaded,
    /// `Zone 1a`: Pinned long-term memories, bookmarks (`<preserved_bookmarks>`), and workspace context.
    MemoriesAndBookmarks,
    /// `Zone 1b`: Rolling `<conversation_summary>` from prior compactions.
    RollingSummary,
    /// `Zone 2`: User prompts and attachments (`Role::User`).
    UserPrompts,
    /// `Zone 2`: Assistant prose responses (`Role::Assistant` text).
    AssistantResponses,
    /// `Zone 2`: Historical `<think>` / `ContentPart::Reasoning` traces (`Stage 1` reclaimable).
    ThinkingReasoning,
    /// `Zone 2`: Assistant `ContentPart::ToolCall` invocations and JSON arguments.
    ToolCalls,
    /// `Zone 2`: `ContentPart::ToolResult` observations (`Stage 2` reclaimable).
    ToolResults,
    /// Remaining usable token headroom (`B_available - B_used`).
    FreeHeadroom,
    /// Reserved generation completion budget + safety margin (`B_reserved`).
    ReservedCompletion,
}

impl ContextCategoryKind {
    /// Human-readable category label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SystemPrompt => "System Prompt & Rules",
            Self::ToolDeclarations => "Tool Declarations (Schemas)",
            Self::SkillsIndex => "Skills Catalog Index",
            Self::SkillsLoaded => "Loaded SKILL.md Bodies",
            Self::MemoriesAndBookmarks => "Memories, Bookmarks & Workspace",
            Self::RollingSummary => "Rolling Compaction Summary",
            Self::UserPrompts => "User Prompts",
            Self::AssistantResponses => "Assistant Responses",
            Self::ThinkingReasoning => "Thinking / Reasoning (<think>)",
            Self::ToolCalls => "Tool Calls (Args)",
            Self::ToolResults => "Tool Results (Observations)",
            Self::FreeHeadroom => "Free Context Headroom",
            Self::ReservedCompletion => "Reserved Completion + Margin",
        }
    }

    /// Prompt cache zone badge (`Z0`, `Z1`, `Z2`, `FREE`, `RSV`).
    #[must_use]
    pub const fn zone_badge(self) -> &'static str {
        match self {
            Self::SystemPrompt | Self::ToolDeclarations | Self::SkillsIndex => "Zone 0 (Pinned KV)",
            Self::SkillsLoaded | Self::MemoriesAndBookmarks => "Zone 1a (Semi-Static)",
            Self::RollingSummary => "Zone 1b (Summary)",
            Self::UserPrompts
            | Self::AssistantResponses
            | Self::ThinkingReasoning
            | Self::ToolCalls
            | Self::ToolResults => "Zone 2 (Dynamic)",
            Self::FreeHeadroom => "Headroom",
            Self::ReservedCompletion => "Reserved",
        }
    }

    /// Unicode block glyph used in the proportional stacked bar.
    #[must_use]
    pub const fn glyph(self) -> char {
        match self {
            Self::SystemPrompt | Self::ToolDeclarations | Self::SkillsIndex => '█',
            Self::SkillsLoaded | Self::MemoriesAndBookmarks | Self::RollingSummary => '▓',
            Self::UserPrompts | Self::AssistantResponses | Self::ToolCalls => '▒',
            Self::ThinkingReasoning | Self::ToolResults => '░',
            Self::FreeHeadroom => '·',
            Self::ReservedCompletion => '▫',
        }
    }

    /// ANSI color escape prefix for CLI rendering.
    #[must_use]
    pub const fn ansi_color(self) -> &'static str {
        match self {
            Self::SystemPrompt => "\x1b[38;5;39m",
            Self::ToolDeclarations => "\x1b[38;5;75m",
            Self::SkillsIndex | Self::SkillsLoaded => "\x1b[38;5;141m",
            Self::MemoriesAndBookmarks => "\x1b[38;5;214m",
            Self::RollingSummary => "\x1b[38;5;220m",
            Self::UserPrompts => "\x1b[38;5;114m",
            Self::AssistantResponses => "\x1b[38;5;159m",
            Self::ThinkingReasoning => "\x1b[38;5;204m",
            Self::ToolCalls => "\x1b[38;5;180m",
            Self::ToolResults => "\x1b[38;5;209m",
            Self::FreeHeadroom => "\x1b[38;5;240m",
            Self::ReservedCompletion => "\x1b[38;5;245m",
        }
    }

    /// Compaction stage label explaining how this category behaves during `/compact`.
    #[must_use]
    pub const fn compaction_disposition(self) -> &'static str {
        match self {
            Self::SystemPrompt | Self::ToolDeclarations | Self::SkillsIndex => {
                "Pinned (Zone 0 RadixKV)"
            }
            Self::SkillsLoaded | Self::MemoriesAndBookmarks => "Preserved (<preserved_bookmarks>)",
            Self::RollingSummary => "Rolling Ledger (<conversation_summary>)",
            Self::ThinkingReasoning => "Reclaimable (Stage 1: /compact reasoning)",
            Self::ToolResults => "Reclaimable (Stage 2: /compact tools)",
            Self::UserPrompts | Self::AssistantResponses | Self::ToolCalls => {
                "Summarizable (Stage 3: /compact summarize)"
            }
            Self::FreeHeadroom => "Available for new turns",
            Self::ReservedCompletion => "Reserved for next generation",
        }
    }
}

/// Itemized token slice for one [`ContextCategoryKind`] in a [`ContextVisualization`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextSegmentSlice {
    /// Category identifier.
    pub kind: ContextCategoryKind,
    /// Human-readable category name.
    pub label: String,
    /// Prompt zone classification (`Zone 0`, `Zone 1`, `Zone 2`, `Headroom`, `Reserved`).
    pub zone: String,
    /// Token count in this category.
    pub tokens: u32,
    /// UTF-8 byte count in this category.
    #[serde(default)]
    pub bytes: usize,
    /// Percentage (`0.0..=100.0`) of `total_used_tokens`.
    pub pct_of_used: f32,
    /// Percentage (`0.0..=100.0`) of `max_context_tokens`.
    pub pct_of_max: f32,
    /// Whether this category is pinned in the static `Zone 0` KV prefix cache.
    pub cached_in_kv_prefix: bool,
    /// Compaction disposition label.
    pub compaction_disposition: String,
}

/// Complete pure-Rust visualization model for `ContextInspectorReport`, consumable by CLI and UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextVisualization {
    /// Ordered slices across all 13 categories (`Zone 0` -> `Zone 1` -> `Zone 2` -> `Headroom` -> `Reserved`).
    pub segments: Vec<ContextSegmentSlice>,
    /// Tokens pinned in `Zone 0` (`system + tools + skills_index`) that remain 100% KV-cache hit across compactions.
    pub kv_prefix_pinned_tokens: u32,
    /// Total tokens currently used (`B_used`).
    pub total_used_tokens: u32,
    /// Usable available budget (`B_available = B_ctx - B_reserved`).
    pub available_tokens: u32,
    /// Model maximum context window (`B_ctx`).
    pub max_context_tokens: u32,
    /// Remaining free tokens (`B_available - B_used`).
    pub free_tokens: u32,
    /// Reserved completion + safety margin tokens (`B_reserved`).
    pub reserved_tokens: u32,
    /// Immediately reclaimable tokens via `/compact`.
    pub reclaimable_tokens: u32,
    /// Auto-compaction trigger threshold in tokens (`available_tokens * auto_compact_trigger_pct / 100`).
    pub auto_compact_trigger_tokens: u32,
    /// Underlying report for per-tool, per-skill, and per-turn drilldowns.
    pub report: ContextInspectorReport,
}

impl ContextInspectorReport {
    /// Builds a structured [`ContextVisualization`] from this inspection report.
    #[must_use]
    // NOLINT: percentage clamped to 0.0..=100.0 fits within f32 range
    #[expect(
        clippy::cast_possible_truncation,
        reason = "percentage clamped to 0.0..=100.0 fits within f32 range"
    )]
    pub fn build_visualization(&self, _bar_width: usize) -> ContextVisualization {
        let max_f = f64::from(self.max_context_tokens.max(1));
        let used_f = f64::from(self.total_used_tokens.max(1));

        let mk_slice = |kind: ContextCategoryKind, tokens: u32, bytes: usize, cached: bool| {
            let pct_of_used = if self.total_used_tokens == 0
                || matches!(
                    kind,
                    ContextCategoryKind::FreeHeadroom | ContextCategoryKind::ReservedCompletion
                ) {
                0.0
            } else {
                ((f64::from(tokens) / used_f) * 100.0).clamp(0.0, 100.0) as f32
            };
            let pct_of_max = ((f64::from(tokens) / max_f) * 100.0).clamp(0.0, 100.0) as f32;
            ContextSegmentSlice {
                kind,
                label: kind.label().to_owned(),
                zone: kind.zone_badge().to_owned(),
                tokens,
                bytes,
                pct_of_used,
                pct_of_max,
                cached_in_kv_prefix: cached,
                compaction_disposition: kind.compaction_disposition().to_owned(),
            }
        };

        let segments = vec![
            mk_slice(
                ContextCategoryKind::SystemPrompt,
                self.system_instructions_tokens,
                self.system_instructions_bytes,
                true,
            ),
            mk_slice(
                ContextCategoryKind::ToolDeclarations,
                self.tools_tokens,
                self.tools_bytes,
                true,
            ),
            mk_slice(
                ContextCategoryKind::SkillsIndex,
                self.skills_index_tokens,
                self.skills_index_bytes,
                true,
            ),
            mk_slice(
                ContextCategoryKind::SkillsLoaded,
                self.skills_loaded_tokens,
                self.skills_loaded_bytes,
                false,
            ),
            mk_slice(
                ContextCategoryKind::MemoriesAndBookmarks,
                self.memories_and_workspace_tokens,
                self.memories_and_workspace_bytes,
                false,
            ),
            mk_slice(
                ContextCategoryKind::RollingSummary,
                self.summary_tokens,
                self.summary_bytes,
                false,
            ),
            mk_slice(
                ContextCategoryKind::UserPrompts,
                self.user_prompts_tokens,
                self.user_prompts_bytes,
                false,
            ),
            mk_slice(
                ContextCategoryKind::AssistantResponses,
                self.assistant_responses_tokens,
                self.assistant_responses_bytes,
                false,
            ),
            mk_slice(
                ContextCategoryKind::ThinkingReasoning,
                self.reasoning_tokens,
                self.reasoning_bytes,
                false,
            ),
            mk_slice(
                ContextCategoryKind::ToolCalls,
                self.tool_calls_tokens,
                self.tool_calls_bytes,
                false,
            ),
            mk_slice(
                ContextCategoryKind::ToolResults,
                self.tool_results_tokens,
                self.tool_results_bytes,
                false,
            ),
            mk_slice(
                ContextCategoryKind::FreeHeadroom,
                self.free_tokens,
                0,
                false,
            ),
            mk_slice(
                ContextCategoryKind::ReservedCompletion,
                self.reserved_tokens,
                0,
                false,
            ),
        ];

        let kv_prefix_pinned_tokens = self
            .system_instructions_tokens
            .saturating_add(self.tools_tokens)
            .saturating_add(self.skills_index_tokens);

        let auto_compact_trigger_tokens = self
            .compaction_policy
            .trigger_threshold_tokens(self.available_tokens);

        ContextVisualization {
            segments,
            kv_prefix_pinned_tokens,
            total_used_tokens: self.total_used_tokens,
            available_tokens: self.available_tokens,
            max_context_tokens: self.max_context_tokens,
            free_tokens: self.free_tokens,
            reserved_tokens: self.reserved_tokens,
            reclaimable_tokens: self.reclaimable_tokens,
            auto_compact_trigger_tokens,
            report: self.clone(),
        }
    }
}

impl ContextVisualization {
    /// Renders a proportional stacked Unicode/ANSI bar representing the context window.
    #[must_use]
    pub fn render_unicode_bar(&self, width: usize, ansi_color: bool) -> String {
        let cols = width.max(16);
        let max_tok = u64::from(self.max_context_tokens.max(1));
        let mut bar = String::with_capacity(cols * 12);
        bar.push('[');
        let mut used_cols = 0usize;
        for seg in &self.segments {
            if seg.tokens == 0 {
                continue;
            }
            let raw_cells = (u64::from(seg.tokens).saturating_mul(cols as u64)).div_ceil(max_tok);
            let cells = usize::try_from(raw_cells)
                .unwrap_or_else(|err| {
                    tracing::debug!(error = %err, "raw_cells usize conversion failed");
                    1
                })
                .max(1)
                .min(cols.saturating_sub(used_cols));
            if cells == 0 {
                continue;
            }
            used_cols = used_cols.saturating_add(cells);
            if ansi_color {
                bar.push_str(seg.kind.ansi_color());
            }
            for _ in 0..cells {
                bar.push(seg.kind.glyph());
            }
            if ansi_color {
                bar.push_str("\x1b[0m");
            }
            if used_cols >= cols {
                break;
            }
        }
        while used_cols < cols {
            bar.push('·');
            used_cols += 1;
        }
        bar.push(']');
        bar
    }

    /// Renders a rich Markdown report suitable for `/context` in both CLI and Flutter UI.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        let mut out = String::with_capacity(2048);
        let bar = self.render_unicode_bar(DEFAULT_CONTEXT_BAR_WIDTH, false);
        let _fmt_res = write!(
            out,
            "### Context Window Visualization (`{:.1}%` used — `{} / {}` tokens)\n\n",
            self.report.utilization_pct(),
            self.total_used_tokens,
            self.max_context_tokens,
        );
        let _fmt_res = write!(
            out,
            "`{bar}`  \n\
             `█` Zone 0 Pinned KV (`{}` tok) · `▓` Zone 1 Semi-Static (`{}` tok) · `▒` Zone 2 Dialogue/Calls (`{}` tok) · `░` Reclaimable `<think>`/Tools (`{}` tok) · `·` Free (`{}` tok) · `▫` Reserved (`{}` tok)\n\n",
            self.kv_prefix_pinned_tokens,
            self.report
                .skills_loaded_tokens
                .saturating_add(self.report.memories_and_workspace_tokens)
                .saturating_add(self.report.summary_tokens),
            self.report.dialogue_tokens,
            self.report
                .reasoning_tokens
                .saturating_add(self.report.tool_results_tokens),
            self.free_tokens,
            self.reserved_tokens,
        );

        out.push_str(
            "| Zone | Category | Tokens | Bytes | % Used | % Window | Compaction / KV Status |\n",
        );
        out.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | :--- |\n");
        for seg in &self.segments {
            if seg.tokens == 0
                && !matches!(
                    seg.kind,
                    ContextCategoryKind::SystemPrompt
                        | ContextCategoryKind::ToolDeclarations
                        | ContextCategoryKind::UserPrompts
                        | ContextCategoryKind::AssistantResponses
                        | ContextCategoryKind::ThinkingReasoning
                        | ContextCategoryKind::ToolResults
                        | ContextCategoryKind::FreeHeadroom
                )
            {
                continue;
            }
            let _fmt_res = writeln!(
                out,
                "| `{}` | **{}** | `{}` | `{}` | `{:.1}%` | `{:.1}%` | {} |",
                seg.zone,
                seg.label,
                seg.tokens,
                format_bytes_compact(seg.bytes),
                seg.pct_of_used,
                seg.pct_of_max,
                seg.compaction_disposition,
            );
        }

        let top_tools: String = self
            .report
            .per_tool_usage
            .iter()
            .take(5)
            .map(|t| {
                format!(
                    "`{}` ({} tok, {})",
                    t.name,
                    t.tokens,
                    format_bytes_compact(t.bytes)
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let top_skills: String = self
            .report
            .per_skill_usage
            .iter()
            .take(5)
            .map(|s| {
                format!(
                    "`{}` [{}] ({} tok, {})",
                    s.name,
                    s.category,
                    s.tokens,
                    format_bytes_compact(s.bytes)
                )
            })
            .collect::<Vec<_>>()
            .join(", ");

        let _fmt_res = write!(
            out,
            "\n- **Active Tools (`{}`)**: {}\n\
             - **Active Skills (`{}`)**: {}\n\
             - **Auto-Compaction Trigger (`{}%` of `{}` available)**: `{}` tokens\n\
             - **Immediately Reclaimable via `/compact`**: `~{}` tokens (`Stage 1 <think>`: `{}` tok · `Stage 2 ToolResult`: `{}` tok)\n\
             - **Drilldown**: run `/context <system|tools|skills|memory|summary|turns|tool_name|skill_name>`\n",
            self.report.per_tool_usage.len(),
            if top_tools.is_empty() {
                "none"
            } else {
                &top_tools
            },
            self.report.per_skill_usage.len(),
            if top_skills.is_empty() {
                "none"
            } else {
                &top_skills
            },
            self.report.compaction_policy.auto_compact_trigger_pct,
            self.available_tokens,
            self.auto_compact_trigger_tokens,
            self.reclaimable_tokens,
            self.report.reasoning_tokens,
            self.report.tool_results_tokens,
        );
        out
    }

    /// Renders an ANSI-styled CLI table for terminal inspection (`/context`).
    #[must_use]
    pub fn render_cli_table(&self, ansi_color: bool) -> String {
        if !ansi_color {
            return self.render_markdown();
        }
        let bar = self.render_unicode_bar(DEFAULT_CONTEXT_BAR_WIDTH, true);
        let mut out = String::with_capacity(2048);
        let _fmt_res = writeln!(
            out,
            "\n\x1b[1;36m╭─ 📊 CONTEXT WINDOW VISUALIZATION ({:.1}% used · {} / {} tokens · {}) ─╮\x1b[0m",
            self.report.utilization_pct(),
            self.total_used_tokens,
            self.max_context_tokens,
            format_bytes_compact(self.report.total_used_bytes),
        );
        let _fmt_res = writeln!(out, "  {bar}");
        for seg in &self.segments {
            if seg.tokens == 0
                && !matches!(
                    seg.kind,
                    ContextCategoryKind::SystemPrompt
                        | ContextCategoryKind::ToolDeclarations
                        | ContextCategoryKind::UserPrompts
                        | ContextCategoryKind::AssistantResponses
                        | ContextCategoryKind::ThinkingReasoning
                        | ContextCategoryKind::ToolResults
                        | ContextCategoryKind::FreeHeadroom
                )
            {
                continue;
            }
            let _fmt_res = writeln!(
                out,
                "  {}{} {:<31}\x1b[0m {:>7} tok ({:>9}) ({:>5.1}% win) · {:<22} · {}",
                seg.kind.ansi_color(),
                seg.kind.glyph(),
                seg.label,
                seg.tokens,
                format_bytes_compact(seg.bytes),
                seg.pct_of_max,
                seg.zone,
                seg.compaction_disposition,
            );
        }
        let _fmt_res = writeln!(
            out,
            "  \x1b[33m⚡ Auto-compact trigger: {} tok ({}% of {} avail) · Reclaimable now: ~{} tok\x1b[0m",
            self.auto_compact_trigger_tokens,
            self.report.compaction_policy.auto_compact_trigger_pct,
            self.available_tokens,
            self.reclaimable_tokens,
        );
        out.push_str(
            "\x1b[1;36m╰──────────────────────────────────────────────────────────────────────╯\x1b[0m\n",
        );
        out
    }
}

impl ContextDrilldownDetail {
    /// Formats this on-demand drilldown detail into a Markdown report for CLI or UI display.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        format!(
            "### {} (`{}` · `{}` tok · `{}`)\n\n{}",
            self.title,
            self.zone_badge,
            self.tokens,
            format_bytes_compact(self.bytes),
            self.body
        )
    }
}
