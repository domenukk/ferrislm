//! Three-Tier Progressive Disclosure TUI Workbench Views (`L134.A.1`).
//!
//! Renders `Tier 1` compact status pills (`<= 4` visible lines per normal turn),
//! `Tier 2` inline expansion (`Ctrl+O` / `Space` reasoning + unified diff + last 12 output lines +
//! pinned 2-line footer), and `Tier 3` (`Enter` / `d`) full-screen inspection modal with
//! `[1] Diff`, `[2] Full Output`, `[3] Subagent Tree`, `[4] Raw JSON`, and sticky bottom active turn footer.

pub use flm_chat::trajectory_view::{
    ActiveTurnStickyFooter, ExplorationStepKind, MAX_NORMAL_TURN_VISIBLE_LINES, ModalInspectionTab,
    ProgressiveDisclosureKeyEvent, ProgressiveDisclosureTier, TIER1_EDIT_DIFF_PREVIEW_LINES,
    TIER1_FAILED_STDERR_EXPAND_LINES, TIER1_ROLLING_SHELL_TAIL_LINES, TIER1_THINKING_PREVIEW_LINES,
    TIER2_INLINE_OUTPUT_TAIL_LINES, Tier1ExplorationGroup, Tier1FileEditCard,
    Tier1ShellExecutionCard, Tier1SubagentMiniCard, Tier1ThinkingHeader, TurnChangesSummaryBanner,
    TurnProgressiveTrajectoryView, extract_thinking_topic,
};

/// Interactive CLI/TUI progressive disclosure workbench controller (`L134.A.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct TuiProgressiveDisclosureWorkbench {
    /// Underlying turn trajectory progressive disclosure view state.
    pub view: TurnProgressiveTrajectoryView,
    /// Whether ANSI color sequences are enabled on the terminal.
    pub ansi_color: bool,
}

impl TuiProgressiveDisclosureWorkbench {
    /// Creates a new [`TuiProgressiveDisclosureWorkbench`] wrapping a [`TurnProgressiveTrajectoryView`].
    #[must_use]
    pub const fn new(view: TurnProgressiveTrajectoryView, ansi_color: bool) -> Self {
        Self { view, ansi_color }
    }

    /// Dispatches a keyboard shortcut or chord to the workbench view state machine and returns the updated frame.
    pub fn on_key(&mut self, event: ProgressiveDisclosureKeyEvent) -> String {
        self.view.handle_key_event(event);
        self.render_frame()
    }

    /// Returns the visible Tier 1 lines (strictly `<= MAX_NORMAL_TURN_VISIBLE_LINES` (`4`) for a normal turn).
    #[must_use]
    pub fn tier1_visible_lines(&self) -> Vec<String> {
        self.view.render_tier1_compact_lines(self.ansi_color)
    }

    /// Renders the active TUI frame for the current [`ProgressiveDisclosureTier`].
    #[must_use]
    pub fn render_frame(&self) -> String {
        self.view.render_current_tier(self.ansi_color)
    }

    /// Renders the sticky bottom active turn footer (`│ [build] · 3 tools · +18 -4 · 2.1s`).
    #[must_use]
    pub fn render_sticky_turn_footer(&self) -> String {
        self.view.sticky_footer.format_sticky_turn_footer()
    }
}
