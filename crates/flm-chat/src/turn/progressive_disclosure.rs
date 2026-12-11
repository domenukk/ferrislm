//! Three-Tier Progressive Disclosure Renderer for agent trajectories (`L134.A.1`).
//!
//! Provides Tier 1 compact pill views (`<= 4` lines per normal turn), Tier 2 inline expansion
//! (`Ctrl+O` / `Space`), and Tier 3 full-screen inspection modal (`Enter` / `d`) with Diff, Full Output,
//! Subagent Tree, and Raw JSON tabs.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Maximum number of visible lines for a normal turn in Tier 1 compact disclosure (`<= 4`).
pub const MAX_NORMAL_TURN_VISIBLE_LINES: usize = 4;
/// Number of live rolling shell stdout/stderr lines shown while a command is running in Tier 1C.
pub const TIER1_ROLLING_SHELL_TAIL_LINES: usize = 5;
/// Number of trailing stderr lines auto-expanded in red when a shell command exits non-zero in Tier 1C.
pub const TIER1_FAILED_STDERR_EXPAND_LINES: usize = 15;
/// Number of dim preview lines shown under an active `<think>` header in Tier 1B.
pub const TIER1_THINKING_PREVIEW_LINES: usize = 3;
/// Number of compact diff preview lines shown under a file edit card in Tier 1C.
pub const TIER1_EDIT_DIFF_PREVIEW_LINES: usize = 4;
/// Number of trailing tool output lines rendered in Tier 2 inline expansion (`Ctrl+O` / `Space`).
pub const TIER2_INLINE_OUTPUT_TAIL_LINES: usize = 12;

const ANSI_DIM_CODE: &str = "\x1b[90m";
const ANSI_RED_CODE: &str = "\x1b[31m";
const ANSI_BOLD_CODE: &str = "\x1b[1m";
const ANSI_RESET_CODE: &str = "\x1b[0m";

/// Progressive disclosure tier for ongoing and completed agent turns (`L134.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProgressiveDisclosureTier {
    /// Tier 1 compact view (`<= 4` lines per normal turn).
    Tier1Compact,
    /// Tier 2 inline expanded view (`Ctrl+O` / `Space`).
    Tier2InlineExpanded,
    /// Tier 3 full-screen inspection modal (`Enter` / `d`).
    Tier3FullscreenModal,
}

/// Selectable inspection tabs inside the Tier 3 full-screen modal (`Enter` / `d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModalInspectionTab {
    /// Unified diff inspection tab (`[1] Diff`).
    Diff,
    /// Full command and tool output tab (`[2] Full Output`).
    FullOutput,
    /// Subagent execution tree tab (`[3] Subagent Tree`).
    SubagentTree,
    /// Raw JSON trajectory inspection tab (`[4] Raw JSON`).
    RawJson,
}

impl ModalInspectionTab {
    /// Returns the 1-indexed numeric shortcut (`1..=4`) and label for this modal tab.
    #[must_use]
    pub const fn header_badge(self, is_active: bool) -> &'static str {
        match (self, is_active) {
            (Self::Diff, true) => "*[1] Diff*",
            (Self::Diff, false) => "[1] Diff",
            (Self::FullOutput, true) => "*[2] Full Output*",
            (Self::FullOutput, false) => "[2] Full Output",
            (Self::SubagentTree, true) => "*[3] Subagent Tree*",
            (Self::SubagentTree, false) => "[3] Subagent Tree",
            (Self::RawJson, true) => "*[4] Raw JSON*",
            (Self::RawJson, false) => "[4] Raw JSON",
        }
    }

    /// Returns all 4 modal inspection tabs in canonical display order.
    #[must_use]
    pub const fn all() -> [Self; 4] {
        [
            Self::Diff,
            Self::FullOutput,
            Self::SubagentTree,
            Self::RawJson,
        ]
    }
}

/// Keyboard events handled by the progressive disclosure trajectory controller (`L134.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProgressiveDisclosureKeyEvent {
    /// Toggle between Tier 1 compact and Tier 2 inline expanded (`Ctrl+O`).
    CtrlO,
    /// Toggle between Tier 1 compact and Tier 2 inline expanded (`Space`).
    Space,
    /// Toggle reasoning block expansion (`Alt+T`).
    AltT,
    /// Open Tier 3 full-screen inspection modal (`Enter`).
    Enter,
    /// Open Tier 3 full-screen inspection modal directly on the Diff tab (`d`).
    KeyD,
    /// Select Modal Tab 1 (`Diff`).
    Tab1,
    /// Select Modal Tab 2 (`FullOutput`).
    Tab2,
    /// Select Modal Tab 3 (`SubagentTree`).
    Tab3,
    /// Select Modal Tab 4 (`RawJson`).
    Tab4,
    /// Close modal / collapse back to Tier 1 compact (`Escape`).
    Escape,
    /// Focus first subagent (`Ctrl+X Down`).
    CtrlXDown,
    /// Unfocus subagent / return to parent (`Ctrl+X Up`).
    CtrlXUp,
    /// Focus previous subagent (`Ctrl+X Left`).
    CtrlXLeft,
    /// Focus next subagent (`Ctrl+X Right`).
    CtrlXRight,
    /// Undo turn (`Ctrl+X U`).
    CtrlXUndo,
    /// Redo turn (`Ctrl+X R`).
    CtrlXRedo,
}

/// Classification of read-only exploration operations coalesced in Tier 1A.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExplorationStepKind {
    /// Read-only file or directory inspection (`read_file`, `view_file`, `list_dir`, `glob`).
    ReadFile,
    /// Pattern or web search (`grep`, `search_web`, `web_search`).
    SearchPattern,
}

impl ExplorationStepKind {
    /// Classifies a tool name if it belongs to Tier 1A read-only exploration.
    #[must_use]
    pub fn from_tool_name(tool_name: &str) -> Option<Self> {
        match tool_name {
            "read_file" | "view_file" | "list_dir" | "glob" => Some(Self::ReadFile),
            "grep" | "search_web" | "web_search" => Some(Self::SearchPattern),
            _ => None,
        }
    }
}

/// Tier 1A coalesced read-only exploration group (`Read N files` / `▸ Explored N files · Searched M patterns`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier1ExplorationGroup {
    /// Number of files read in this group.
    pub files_read: usize,
    /// Number of search patterns executed in this group.
    pub patterns_searched: usize,
    /// Total elapsed wall-clock time in milliseconds.
    pub duration_ms: u64,
    /// Currently active file path being read, if still in progress.
    pub active_reading_path: Option<String>,
    /// Line range `(start, end)` of the active read operation, if specified.
    pub active_line_range: Option<(u32, u32)>,
}

impl Tier1ExplorationGroup {
    /// Formats the concise single-line status pill (`Read N files`).
    #[must_use]
    pub fn format_status_pill(&self) -> String {
        if self.patterns_searched == 0 {
            format!("Read {} files", self.files_read)
        } else {
            format!(
                "Read {} files · Searched {} patterns",
                self.files_read, self.patterns_searched
            )
        }
    }

    /// Formats the coalesced expandable exploration pill (`▸ Explored N files · Searched M patterns (1.1s)  [Ctrl+O to expand]`).
    #[must_use]
    pub fn format_coalesced_pill(&self) -> String {
        if let Some(ref path) = self.active_reading_path {
            if let Some((start, end)) = self.active_line_range {
                return format!("⠋ Reading {path} (L{start}–{end})…");
            }
            return format!("⠋ Reading {path}…");
        }
        let secs = Duration::from_millis(self.duration_ms).as_secs_f64();
        format!(
            "▸ Explored {} files · Searched {} patterns ({secs:.1}s)  [Ctrl+O to expand] · {}",
            self.files_read,
            self.patterns_searched,
            self.format_status_pill()
        )
    }
}

/// Extracts the latest Markdown heading (`# ...`) or bold topic phrase (`**...**`) from `<think>` tokens.
#[must_use]
pub fn extract_thinking_topic(reasoning_text: &str) -> String {
    let mut latest_topic: Option<String> = None;
    for raw_line in reasoning_text.lines() {
        let trimmed = raw_line.trim().trim_start_matches("<think>").trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(heading) = trimmed.strip_prefix('#') {
            let clean = heading.trim_start_matches('#').trim();
            if !clean.is_empty() {
                latest_topic = Some(clean.to_owned());
                continue;
            }
        }
        if let Some(start_idx) = trimmed.find("**") {
            let after_start = &trimmed[(start_idx + 2)..];
            if let Some(end_idx) = after_start.find("**") {
                let bold = after_start[..end_idx].trim();
                if !bold.is_empty() {
                    latest_topic = Some(bold.to_owned());
                }
            }
        }
    }
    if let Some(topic) = latest_topic {
        return topic;
    }
    let fallback = reasoning_text
        .lines()
        .map(|l| l.trim().trim_start_matches("<think>").trim())
        .find(|l| !l.is_empty())
        .unwrap_or("Analyzing task");
    let chars: Vec<char> = fallback.chars().collect();
    if chars.len() > 48 {
        let prefix: String = chars.into_iter().take(45).collect();
        format!("{prefix}...")
    } else {
        fallback
            .trim_end_matches('…')
            .trim_end_matches('.')
            .to_owned()
    }
}

/// Tier 1B topic-extracted auto-collapsing thinking block (`⠋ Thinking: <topic>…` -> `▸ Thought · <topic>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier1ThinkingHeader {
    /// Raw `<think>` reasoning text accumulated so far.
    pub reasoning_text: String,
    /// Elapsed thinking duration in milliseconds.
    pub duration_ms: u64,
    /// Number of reasoning tokens generated.
    pub token_count: usize,
    /// Whether the model is actively streaming `<think>` tokens right now.
    pub is_active: bool,
}

impl Tier1ThinkingHeader {
    /// Extracted topic phrase from `reasoning_text`.
    #[must_use]
    pub fn topic(&self) -> String {
        extract_thinking_topic(&self.reasoning_text)
    }

    /// Formats either the active header with rolling 3-line preview or the auto-collapsed single muted line.
    #[must_use]
    pub fn format_header(&self) -> String {
        self.format_header_expanded(false)
    }

    /// Formats the header, supporting explicit expansion (`Alt+T`).
    #[must_use]
    pub fn format_header_expanded(&self, expanded: bool) -> String {
        let topic = self.topic();
        let secs = Duration::from_millis(self.duration_ms).as_secs_f64();
        if self.is_active {
            let mut out = format!("⠋ Thinking: {topic}… ({secs:.1}s)");
            let tail_lines: Vec<&str> = self
                .reasoning_text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .rev()
                .take(TIER1_THINKING_PREVIEW_LINES)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            for line in tail_lines {
                out.push_str("\n  │ ");
                out.push_str(line);
            }
            out
        } else if expanded {
            let mut out = format!(
                "▾ Thought · {topic} ({secs:.1}s · {} tok)  [Alt+T to collapse]",
                self.token_count
            );
            for line in self
                .reasoning_text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
            {
                out.push_str("\n  │ ");
                out.push_str(line);
            }
            out
        } else {
            format!(
                "▸ Thought · {topic} ({secs:.1}s · {} tok)  [Alt+T to view]",
                self.token_count
            )
        }
    }
}

/// Tier 1C compact file-edit diff card (`Edited path (+A -D)` + formatter & LSP status).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier1FileEditCard {
    /// Relative workspace file path modified.
    pub path: String,
    /// Number of added lines.
    pub added_lines: usize,
    /// Number of removed lines.
    pub removed_lines: usize,
    /// Name of the auto-formatter run after the edit, if any.
    pub formatter_name: Option<String>,
    /// Number of LSP errors reported after the edit.
    pub lsp_error_count: usize,
    /// Compact preview lines from the unified diff.
    pub diff_preview_lines: Vec<String>,
}

impl Tier1FileEditCard {
    /// Formats the concise single-line status pill (`Edited <path> (+<added> -<removed>)`).
    #[must_use]
    pub fn format_status_pill(&self) -> String {
        format!(
            "Edited {} (+{} -{})",
            self.path, self.added_lines, self.removed_lines
        )
    }

    /// Formats the Tier 1C compact card (`✎ Edited <path> (+A -D) · ✓ <fmt> · ✓ LSP: <N> errors`).
    #[must_use]
    pub fn format_compact_card(&self, include_preview: bool) -> String {
        let fmt_badge = self
            .formatter_name
            .as_deref()
            .map_or_else(String::new, |f| format!(" · ✓ {f}"));
        let lsp_badge = if self.lsp_error_count == 0 {
            " · ✓ LSP: 0 errors".to_owned()
        } else {
            format!(" · ✗ LSP: {} errors", self.lsp_error_count)
        };
        let mut out = format!(
            "✎ Edited {} (+{} -{}){fmt_badge}{lsp_badge}",
            self.path, self.added_lines, self.removed_lines
        );
        if include_preview {
            for line in self
                .diff_preview_lines
                .iter()
                .take(TIER1_EDIT_DIFF_PREVIEW_LINES)
            {
                out.push_str("\n  │ ");
                out.push_str(line);
            }
        }
        out
    }
}

/// Tier 1C shell command execution card with rolling 5-line tail while running,
/// single-line collapse on `exit_code == 0`, and 15-line red stderr auto-expansion on `exit_code != 0`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier1ShellExecutionCard {
    /// Shell command string executed.
    pub command: String,
    /// Elapsed command runtime in milliseconds.
    pub duration_ms: u64,
    /// Process exit code once finished, or `None` while running.
    pub exit_code: Option<i32>,
    /// Captured standard output lines.
    pub stdout_lines: Vec<String>,
    /// Captured standard error lines.
    pub stderr_lines: Vec<String>,
}

impl Tier1ShellExecutionCard {
    /// Formats the single-line status pill (`Ran <cmd> (0.3s, exit 0)`).
    #[must_use]
    pub fn format_status_pill(&self) -> String {
        let secs = Duration::from_millis(self.duration_ms).as_secs_f64();
        match self.exit_code {
            Some(code) => format!("Ran {} ({secs:.1}s, exit {code})", self.command),
            None => format!("Running {} ({secs:.1}s)…", self.command),
        }
    }

    /// Formats the Tier 1C view according to the exit-code progressive disclosure contract.
    #[must_use]
    pub fn format_tier1_view(&self, ansi_color: bool) -> String {
        let secs = Duration::from_millis(self.duration_ms).as_secs_f64();
        match self.exit_code {
            None => {
                let mut out = format!("⠋ $ {} ({secs:.1}s)", self.command);
                let mut combined: Vec<(&str, bool)> = self
                    .stdout_lines
                    .iter()
                    .map(|s| (s.as_str(), false))
                    .collect();
                for l in &self.stderr_lines {
                    combined.push((l.as_str(), true));
                }
                let skip = combined
                    .len()
                    .saturating_sub(TIER1_ROLLING_SHELL_TAIL_LINES);
                for (line, is_err) in combined.into_iter().skip(skip) {
                    if ansi_color {
                        let color = if is_err { ANSI_RED_CODE } else { ANSI_DIM_CODE };
                        out.push('\n');
                        out.push_str(color);
                        out.push_str("  │ ");
                        out.push_str(line);
                        out.push_str(ANSI_RESET_CODE);
                    } else {
                        out.push_str("\n  │ ");
                        out.push_str(line);
                    }
                }
                out
            }
            Some(0) => format!(
                "✓ $ {} ({secs:.1}s) · {}",
                self.command,
                self.format_status_pill()
            ),
            Some(code) => {
                let mut out = format!(
                    "✗ $ {} ({secs:.1}s, exit {code}) · {}",
                    self.command,
                    self.format_status_pill()
                );
                let skip = self
                    .stderr_lines
                    .len()
                    .saturating_sub(TIER1_FAILED_STDERR_EXPAND_LINES);
                for err_line in self.stderr_lines.iter().skip(skip) {
                    if ansi_color {
                        out.push('\n');
                        out.push_str(ANSI_RED_CODE);
                        out.push_str("  │ ");
                        out.push_str(err_line);
                        out.push_str(ANSI_RESET_CODE);
                    } else {
                        out.push_str("\n  │ [stderr] ");
                        out.push_str(err_line);
                    }
                }
                out
            }
        }
    }
}

/// Tier 1C live subagent mini-card (`N subagents running` / `▣ Subagent #1 · ...`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier1SubagentMiniCard {
    /// 1-based display index of the subagent.
    pub index: usize,
    /// Human-readable role title of the subagent.
    pub role_title: String,
    /// Short model tier or model badge.
    pub model_badge: String,
    /// Current step number in the subagent's loop.
    pub step_number: usize,
    /// Name and summary of the subagent's active tool call.
    pub active_tool: String,
    /// Whether the subagent is still actively running.
    pub is_running: bool,
}

impl Tier1SubagentMiniCard {
    /// Formats the aggregate running status pill (`N subagents running`).
    #[must_use]
    pub fn format_running_count_pill(active_count: usize) -> String {
        format!("{active_count} subagents running")
    }

    /// Formats the live mini-card (`▣ Subagent #1 · Windows Researcher [flash] · Step 3 · ⠋ shell: cargo check  [Ctrl+X ↓ Inspect]`).
    #[must_use]
    pub fn format_mini_card(&self) -> String {
        let state_glyph = if self.is_running { "⠋" } else { "✓" };
        format!(
            "▣ Subagent #{} · {} [{}] · Step {} · {state_glyph} {}  [Ctrl+X ↓ Inspect]",
            self.index, self.role_title, self.model_badge, self.step_number, self.active_tool
        )
    }
}

/// Tier 2 & Tier 3 sticky bottom active turn footer and 2-line transient execution footer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveTurnStickyFooter {
    /// Active agent profile name (e.g. `"build"`, `"plan"`).
    pub agent_profile: String,
    /// Current parallel tool execution wave index.
    pub wave_index: usize,
    /// Number of completed tool calls in the current wave/turn.
    pub completed_tools: usize,
    /// Total number of tool calls scheduled in the current wave/turn.
    pub total_tools: usize,
    /// Total lines added across workspace files in this turn.
    pub added_lines: usize,
    /// Total lines removed across workspace files in this turn.
    pub removed_lines: usize,
    /// Total turn elapsed duration in milliseconds.
    pub duration_ms: u64,
    /// Number of currently running child subagents.
    pub active_subagents: usize,
    /// Live local GPU/CPU decode throughput in tokens per second.
    pub tok_per_sec: f64,
    /// Active context window utilization percentage (`0..=100`).
    pub context_utilization_pct: u8,
    /// Number of intermediate tool steps folded into compact pills.
    pub folded_step_count: usize,
}

impl ActiveTurnStickyFooter {
    /// Formats the sticky bottom active turn footer (`│ [build] · 3 tools · +18 -4 · 2.1s`).
    #[must_use]
    pub fn format_sticky_turn_footer(&self) -> String {
        let secs = Duration::from_millis(self.duration_ms).as_secs_f64();
        format!(
            "│ [{}] · {} tools · +{} -{} · {secs:.1}s",
            self.agent_profile, self.total_tools, self.added_lines, self.removed_lines
        )
    }

    /// Formats the Tier 2 pinned 2-line transient execution status footer.
    #[must_use]
    pub fn format_pinned_two_line_footer(&self) -> String {
        format!(
            "⠋ [Wave {} · {}/{} tools] · Subagents: {} active · Local GPU: {:.1} tok/s · Context: {}%\n[Esc] Stop  [Ctrl+O] Details ({} folded)  [Alt+T] Thoughts  [Ctrl+B] Background  [Enter] Steer",
            self.wave_index,
            self.completed_tools,
            self.total_tools,
            self.active_subagents,
            self.tok_per_sec,
            self.context_utilization_pct,
            self.folded_step_count
        )
    }
}

/// Tier 3 1-line Turn Changes Summary Banner preceding the high-contrast final assistant answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnChangesSummaryBanner {
    /// Number of modified files in the turn.
    pub modified_files: usize,
    /// Total added lines across modified files.
    pub added_lines: usize,
    /// Total removed lines across modified files.
    pub removed_lines: usize,
}

impl TurnChangesSummaryBanner {
    /// Formats the 1-line summary banner (`✎ Modified 2 files (+34 -8) · [Ctrl+X U] Undo · [Diff]`).
    #[must_use]
    pub fn format_banner(&self) -> String {
        format!(
            "✎ Modified {} files (+{} -{}) · [Ctrl+X U] Undo · [Diff]",
            self.modified_files, self.added_lines, self.removed_lines
        )
    }

    /// Formats the Tier 3 final assistant answer preceded by the 1-line Turn Changes Summary Banner.
    #[must_use]
    pub fn format_final_answer_with_banner(&self, final_answer: &str, ansi_color: bool) -> String {
        let mut out = self.format_banner();
        for line in final_answer.lines() {
            if ansi_color {
                out.push('\n');
                out.push_str(ANSI_BOLD_CODE);
                out.push('┃');
                out.push_str(ANSI_RESET_CODE);
                out.push(' ');
                out.push_str(line);
            } else {
                out.push_str("\n┃ ");
                out.push_str(line);
            }
        }
        out.push_str("\n  [Ctrl+X Y] Copy");
        out
    }
}

/// Complete Three-Tier Progressive Disclosure trajectory view state for a turn (`L134.A.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnProgressiveTrajectoryView {
    /// Currently active disclosure tier.
    pub tier: ProgressiveDisclosureTier,
    /// Whether the `<think>` block is explicitly expanded (`Alt+T`).
    pub thinking_expanded: bool,
    /// Currently selected tab in the Tier 3 full-screen inspection modal.
    pub active_modal_tab: ModalInspectionTab,
    /// Index of the focused child subagent (`0` when focused on parent).
    pub focused_subagent_index: usize,
    /// Count of `/undo` operations triggered from the trajectory controller.
    pub undo_count: usize,
    /// Count of `/redo` operations triggered from the trajectory controller.
    pub redo_count: usize,
    /// Coalesced Tier 1A read-only exploration group, if any.
    pub exploration: Option<Tier1ExplorationGroup>,
    /// Tier 1B topic-extracted thinking header, if any.
    pub thinking: Option<Tier1ThinkingHeader>,
    /// Tier 1C file edit cards recorded during this turn.
    pub file_edits: Vec<Tier1FileEditCard>,
    /// Tier 1C shell command execution cards recorded during this turn.
    pub shell_commands: Vec<Tier1ShellExecutionCard>,
    /// Tier 1C child subagent mini-cards recorded during this turn.
    pub subagents: Vec<Tier1SubagentMiniCard>,
    /// Complete unified diff text for Tier 2 and Tier 3 inspection.
    pub unified_diff: String,
    /// Full tool/command output lines for Tier 2 tail and Tier 3 inspection.
    pub output_lines: Vec<String>,
    /// Serialized raw JSON trajectory representation for Modal Tab 4.
    pub raw_json: String,
    /// Sticky active turn footer metrics.
    pub sticky_footer: ActiveTurnStickyFooter,
    /// Optional 1-line turn changes summary banner when files were modified.
    pub changes_banner: Option<TurnChangesSummaryBanner>,
    /// Optional final assistant response text.
    pub final_answer: Option<String>,
}

impl TurnProgressiveTrajectoryView {
    /// Applies a keyboard shortcut event to transition between progressive disclosure tiers and modal tabs.
    pub const fn handle_key_event(&mut self, event: ProgressiveDisclosureKeyEvent) {
        match event {
            ProgressiveDisclosureKeyEvent::CtrlO | ProgressiveDisclosureKeyEvent::Space => {
                self.tier = match self.tier {
                    ProgressiveDisclosureTier::Tier1Compact => {
                        ProgressiveDisclosureTier::Tier2InlineExpanded
                    }
                    ProgressiveDisclosureTier::Tier2InlineExpanded
                    | ProgressiveDisclosureTier::Tier3FullscreenModal => {
                        ProgressiveDisclosureTier::Tier1Compact
                    }
                };
            }
            ProgressiveDisclosureKeyEvent::AltT => self.thinking_expanded = !self.thinking_expanded,
            ProgressiveDisclosureKeyEvent::Enter => {
                self.tier = ProgressiveDisclosureTier::Tier3FullscreenModal;
            }
            ProgressiveDisclosureKeyEvent::KeyD => {
                self.tier = ProgressiveDisclosureTier::Tier3FullscreenModal;
                self.active_modal_tab = ModalInspectionTab::Diff;
            }
            ProgressiveDisclosureKeyEvent::Tab1 => self.active_modal_tab = ModalInspectionTab::Diff,
            ProgressiveDisclosureKeyEvent::Tab2 => {
                self.active_modal_tab = ModalInspectionTab::FullOutput;
            }
            ProgressiveDisclosureKeyEvent::Tab3 => {
                self.active_modal_tab = ModalInspectionTab::SubagentTree;
            }
            ProgressiveDisclosureKeyEvent::Tab4 => {
                self.active_modal_tab = ModalInspectionTab::RawJson;
            }
            ProgressiveDisclosureKeyEvent::Escape => {
                self.tier = ProgressiveDisclosureTier::Tier1Compact;
            }
            ProgressiveDisclosureKeyEvent::CtrlXDown => {
                if !self.subagents.is_empty() && self.focused_subagent_index == 0 {
                    self.focused_subagent_index = 1;
                }
            }
            ProgressiveDisclosureKeyEvent::CtrlXUp => self.focused_subagent_index = 0,
            ProgressiveDisclosureKeyEvent::CtrlXLeft => {
                if self.focused_subagent_index > 1 {
                    self.focused_subagent_index = self.focused_subagent_index.saturating_sub(1);
                }
            }
            ProgressiveDisclosureKeyEvent::CtrlXRight => {
                if self.focused_subagent_index > 0
                    && self.focused_subagent_index < self.subagents.len()
                {
                    self.focused_subagent_index = self.focused_subagent_index.saturating_add(1);
                }
            }
            ProgressiveDisclosureKeyEvent::CtrlXUndo => {
                self.undo_count = self.undo_count.saturating_add(1);
            }
            ProgressiveDisclosureKeyEvent::CtrlXRedo => {
                self.redo_count = self.redo_count.saturating_add(1);
            }
        }
    }

    /// Renders Tier 1 compact status pills (`<= 4` visible lines per normal turn).
    #[must_use]
    pub fn render_tier1_compact_lines(&self, ansi_color: bool) -> Vec<String> {
        let mut lines: Vec<String> = Vec::with_capacity(MAX_NORMAL_TURN_VISIBLE_LINES);
        if let Some(ref exp) = self.exploration {
            lines.push(exp.format_coalesced_pill());
        }
        if let Some(ref th) = self.thinking {
            lines.push(th.format_header_expanded(self.thinking_expanded));
        }
        if let Some(first_edit) = self.file_edits.first() {
            lines.push(first_edit.format_compact_card(false));
        }
        if let Some(first_shell) = self.shell_commands.first() {
            lines.push(first_shell.format_tier1_view(ansi_color));
        }
        let running_subagents = self.subagents.iter().filter(|s| s.is_running).count();
        if lines.len() < MAX_NORMAL_TURN_VISIBLE_LINES
            && running_subagents > 0
            && let Some(first_sub) = self.subagents.first()
        {
            lines.push(format!(
                "{} · {}",
                Tier1SubagentMiniCard::format_running_count_pill(running_subagents),
                first_sub.format_mini_card()
            ));
        }
        lines.truncate(MAX_NORMAL_TURN_VISIBLE_LINES);
        lines
    }

    /// Renders Tier 2 (`Ctrl+O` / `Space`) inline expansion: reasoning + unified diff + last 12 output lines + sticky footer.
    #[must_use]
    pub fn render_tier2_inline_expanded(&self) -> String {
        let mut out = String::new();
        if let Some(ref th) = self.thinking {
            out.push_str(&th.format_header());
            out.push_str("\nReasoning:\n");
            out.push_str(th.reasoning_text.trim());
            out.push('\n');
        }
        if !self.unified_diff.trim().is_empty() {
            out.push_str("Unified Diff:\n");
            out.push_str(self.unified_diff.trim());
            out.push('\n');
        }
        let skip = self
            .output_lines
            .len()
            .saturating_sub(TIER2_INLINE_OUTPUT_TAIL_LINES);
        let tail: Vec<&str> = self
            .output_lines
            .iter()
            .skip(skip)
            .map(String::as_str)
            .collect();
        out.push_str("Last ");
        out.push_str(&TIER2_INLINE_OUTPUT_TAIL_LINES.to_string());
        out.push_str(" Output Lines (");
        out.push_str(&tail.len().to_string());
        out.push_str(" shown):\n");
        for line in tail {
            out.push_str("  │ ");
            out.push_str(line);
            out.push('\n');
        }
        out.push_str(&self.sticky_footer.format_pinned_two_line_footer());
        out.push('\n');
        out.push_str(&self.sticky_footer.format_sticky_turn_footer());
        out
    }

    /// Renders Tier 3 (`Enter` / `d`) full-screen inspection modal with `[1] Diff`, `[2] Full Output`,
    /// `[3] Subagent Tree`, and `[4] Raw JSON` tabs.
    #[must_use]
    pub fn render_tier3_fullscreen_modal(&self) -> String {
        let tabs: Vec<&str> = ModalInspectionTab::all()
            .iter()
            .map(|t| t.header_badge(*t == self.active_modal_tab))
            .collect();
        let mut out = format!(
            "╔══ Full-Screen Turn Inspection Modal ({}) ══╗\n",
            tabs.join("  ")
        );
        match self.active_modal_tab {
            ModalInspectionTab::Diff => {
                out.push_str(self.unified_diff.trim());
                out.push('\n');
            }
            ModalInspectionTab::FullOutput => {
                for line in &self.output_lines {
                    out.push_str(line);
                    out.push('\n');
                }
            }
            ModalInspectionTab::SubagentTree => {
                if self.subagents.is_empty() {
                    out.push_str("No child subagents spawned in this turn.\n");
                } else {
                    for sub in &self.subagents {
                        out.push_str("├─ ");
                        out.push_str(&sub.format_mini_card());
                        out.push('\n');
                    }
                }
            }
            ModalInspectionTab::RawJson => {
                out.push_str(self.raw_json.trim());
                out.push('\n');
            }
        }
        if let (Some(banner), Some(answer)) = (&self.changes_banner, &self.final_answer) {
            out.push_str(&banner.format_final_answer_with_banner(answer, false));
            out.push('\n');
        }
        out.push_str(&self.sticky_footer.format_sticky_turn_footer());
        out
    }

    /// Renders the current disclosure view corresponding to `self.tier`.
    #[must_use]
    pub fn render_current_tier(&self, ansi_color: bool) -> String {
        match self.tier {
            ProgressiveDisclosureTier::Tier1Compact => {
                self.render_tier1_compact_lines(ansi_color).join("\n")
            }
            ProgressiveDisclosureTier::Tier2InlineExpanded => self.render_tier2_inline_expanded(),
            ProgressiveDisclosureTier::Tier3FullscreenModal => self.render_tier3_fullscreen_modal(),
        }
    }
}
