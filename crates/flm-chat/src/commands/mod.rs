//! Slash command dispatchers and multi-agent workflow commands (`L113.B.2`, `L130.C.1`).

#[cfg(not(target_arch = "wasm32"))]
pub mod advisor_cmd;
#[cfg(not(target_arch = "wasm32"))]
pub mod batch_cmd;
pub mod custom_markdown_commands;
pub mod insights_recap;
#[cfg(not(target_arch = "wasm32"))]
pub mod permissions_doctor;
pub mod plan_mode;
/// Code review models and logic (`L78.E.1`).
#[cfg(not(target_arch = "wasm32"))]
pub mod review;
pub mod rewind_modes;
#[cfg(not(target_arch = "wasm32"))]
pub mod simplify;
#[cfg(not(target_arch = "wasm32"))]
pub mod slash_btw_side;
#[cfg(not(target_arch = "wasm32"))]
pub mod slash_commands;
#[cfg(not(target_arch = "wasm32"))]
mod slash_commands_claude_parity;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod slash_commands_ext;
#[cfg(not(target_arch = "wasm32"))]
mod slash_commands_ext_tail;
#[cfg(not(target_arch = "wasm32"))]
mod slash_commands_memory_and_ledger;
#[cfg(not(target_arch = "wasm32"))]
pub mod slash_outcome;
#[cfg(not(target_arch = "wasm32"))]
mod vcs_undo_redo;
#[cfg(not(target_arch = "wasm32"))]
pub mod verify_cmd;

/// Unified 4-way `/rewind` (`L78.C.1`) and VCS-backed bidirectional `/undo` & `/redo` (`L130.C.1`).
pub mod rewind {
    pub use super::rewind_modes::*;
    #[cfg(not(target_arch = "wasm32"))]
    pub use super::vcs_undo_redo::*;
}

pub use custom_markdown_commands::{
    CommandSafetyPolicy, CustomCommandFileAttachment, CustomCommandFrontmatter,
    CustomCommandSourceKind, CustomMarkdownCommandRegistry, CustomMarkdownCommandTemplate,
    ExpandedCustomCommand, ShellInterpolationRecord, expand_custom_markdown_command,
    parse_custom_markdown_command, tokenize_command_arguments,
};
pub use insights_recap::{
    FrictionHotspot, FrictionKind, MAX_ACTIVE_SESSION_LOOPS, MAX_LOOP_INTERVAL_SECS,
    MIN_LOOP_INTERVAL_SECS, RecapTailState, SESSION_LOOP_ID_PREFIX, SessionInsightsReport,
    SessionLoopRegistry, SessionLoopSpec, SessionRecap, ToolUsageStat, escape_html,
    parse_loop_interval,
};
#[cfg(not(target_arch = "wasm32"))]
pub use rewind::{
    RedoEntry, RedoStack, TurnDiffFileStat, TurnDiffSummary, TurnVcsGuard, UndoRedoDirection,
    UndoRedoOutcome, execute_vcs_redo, execute_vcs_undo, with_conversation_redo_stack,
};
#[cfg(not(target_arch = "wasm32"))]
pub use slash_outcome::SlashCommandOutcome;
