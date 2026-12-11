#![forbid(unsafe_code)]
//! Canonical [`KeyHostPlatform`], [`KeyContext`]s, and [`KeyAction`]s for keyboard interaction.
//!
//! Defines the 7 priority-ordered contexts and 60 actions for the Unified Keyboard Interaction
//! & Keybindings subsystem (`docs/design/user_control_plane.md` §11).

use std::fmt;

use serde::{Deserialize, Serialize};

/// Host platform class used to resolve `PrimaryMod` (`Meta`/`Cmd` on macOS GUI vs `Ctrl` elsewhere).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum KeyHostPlatform {
    /// macOS desktop GUI (`PrimaryMod` = `Meta` / `⌘`).
    MacOsGui,
    /// Linux or Windows desktop/web GUI (`PrimaryMod` = `Ctrl`).
    #[default]
    LinuxOrWindowsGui,
    /// Terminal CLI / TUI (`PrimaryMod` = `Ctrl`).
    TerminalCli,
}

/// Canonical 7 interaction contexts consolidating Claude Code's 17 contexts (`user_control_plane.md` §11.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyContext {
    /// Highest-priority HITL tool approval & question prompts (Priority 1).
    Confirmation,
    /// Slash command, skill, `@file`, and `@term` completion menu (Priority 2).
    Autocomplete,
    /// Interactive reverse/forward prompt history search (`Ctrl+R` / `Ctrl+S`) (Priority 3).
    HistorySearch,
    /// Pre-mutation diff review, 4-way `/rewind` message selector, and transcript fold view (Priority 4).
    DiffAndRewind,
    /// Generic modal pickers: Command Palette, Model Picker, Theme Picker, Settings, Help, Tabs (Priority 5).
    ModalPicker,
    /// Main prompt composer & foreground task control (Priority 6).
    Chat,
    /// Application-wide global shortcuts & reserved safety interrupts (Priority 7).
    Global,
}

impl KeyContext {
    /// All 7 canonical contexts in strict priority order (1 = highest priority `Confirmation` .. 7 = `Global`).
    pub const ALL_BY_PRIORITY: &[Self] = &[
        Self::Confirmation,
        Self::Autocomplete,
        Self::HistorySearch,
        Self::DiffAndRewind,
        Self::ModalPicker,
        Self::Chat,
        Self::Global,
    ];

    /// Numeric priority rank (`1` = highest priority modal context, `7` = lowest global context).
    #[must_use]
    pub const fn priority_rank(self) -> u8 {
        match self {
            Self::Confirmation => 1,
            Self::Autocomplete => 2,
            Self::HistorySearch => 3,
            Self::DiffAndRewind => 4,
            Self::ModalPicker => 5,
            Self::Chat => 6,
            Self::Global => 7,
        }
    }

    /// Canonical `snake_case` identifier used in `agent.toml` (`[keybindings.<context>]`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Confirmation => "confirmation",
            Self::Autocomplete => "autocomplete",
            Self::HistorySearch => "history_search",
            Self::DiffAndRewind => "diff_and_rewind",
            Self::ModalPicker => "modal_picker",
            Self::Chat => "chat",
            Self::Global => "global",
        }
    }

    /// Maps any of Claude Code's 17 context names (or `ferrisLM`'s 7 canonical names) to [`KeyContext`].
    #[must_use]
    pub fn from_claude_or_canonical(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "confirmation" => Some(Self::Confirmation),
            "autocomplete" => Some(Self::Autocomplete),
            "historysearch" | "history_search" => Some(Self::HistorySearch),
            "diffandrewind" | "diff_and_rewind" | "diffdialog" | "diff_dialog"
            | "messageselector" | "message_selector" | "transcript" => Some(Self::DiffAndRewind),
            "modalpicker" | "modal_picker" | "select" | "modelpicker" | "model_picker"
            | "themepicker" | "theme_picker" | "settings" | "help" | "tabs" | "plugin"
            | "attachments" => Some(Self::ModalPicker),
            "chat" | "task" => Some(Self::Chat),
            "global" | "footer" => Some(Self::Global),
            _ => None,
        }
    }
}

impl fmt::Display for KeyContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical strongly-typed keyboard action across CLI, TUI, Desktop, and Web UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyAction {
    // --- Global (Reserved & App-Wide) ---
    /// Two-stage interrupt (`Ctrl+C`): cancels active tool call first, then turn; 2nd within 2s exits.
    AppInterrupt,
    /// Immediate process/session exit (`Ctrl+D` on empty composer buffer).
    AppExit,
    /// Open Command Palette (`PrimaryMod+K`).
    AppCommandPalette,
    /// Create and open a new conversation (`PrimaryMod+N`).
    AppNewConversation,
    /// Open conversation/transcript search modal (`PrimaryMod+F`).
    AppSearchConversations,
    /// Clear terminal screen (`Ctrl+L`).
    AppClearScreen,
    /// Toggle verbose transcript / tool & thinking block folding (`Ctrl+O`).
    AppToggleTranscript,
    /// Toggle task/TODO drawer (`Ctrl+T`).
    AppToggleTodos,
    /// Toggle left conversation rail (`PrimaryMod+B` in GUI).
    AppToggleLeftRail,
    /// Toggle right workbench inspector (`PrimaryMod+J` in GUI).
    AppToggleRightInspector,
    /// Toggle Studio + right workbench (`PrimaryMod+\` in GUI).
    AppToggleStudio,
    /// Open keyboard shortcuts help dialog (`PrimaryMod+/` or `?`).
    AppShortcutsHelp,
    /// Quick entry dialog (`Alt+Space`).
    AppQuickEntry,
    /// Switch to Workbench Tab 1 (`PrimaryMod+1`: Studio).
    AppWorkbenchTab1,
    /// Switch to Workbench Tab 2 (`PrimaryMod+2`: Files).
    AppWorkbenchTab2,
    /// Switch to Workbench Tab 3 (`PrimaryMod+3`: Diff Review).
    AppWorkbenchTab3,
    /// Switch to Workbench Tab 4 (`PrimaryMod+4`: Timeline).
    AppWorkbenchTab4,
    /// Switch to Workbench Tab 5 (`PrimaryMod+5`: Swarm).
    AppWorkbenchTab5,
    /// Switch to Workbench Tab 6 (`PrimaryMod+6`: Telemetry).
    AppWorkbenchTab6,

    // --- Chat & Foreground Task Composer ---
    /// Submit active prompt (`Enter`).
    ChatSubmit,
    /// Insert newline without submitting (`Shift+Enter`, `Ctrl+J`, `Alt+Enter`).
    ChatNewline,
    /// Cancel active streaming turn or clear unsubmitted composer draft (`Escape`).
    ChatCancelOrClear,
    /// Open 4-way interactive `/rewind` picker (`Escape Escape` double-tap `< 400ms`).
    ChatRewindPicker,
    /// Cycle execution/permission mode (`Standard` -> `PlanReadOnly` -> `Yolo`) (`Shift+Tab`).
    ChatCycleMode,
    /// Open current draft in external `$EDITOR` / expanded Markdown modal (`Ctrl+G`, `Ctrl+X Ctrl+E`).
    ChatExternalEditor,
    /// Push current draft onto `PromptStashStack` (`Ctrl+S`).
    ChatStashPush,
    /// Pop latest draft from `PromptStashStack` (`Ctrl+U`).
    ChatStashPop,
    /// Paste image/attachment from system clipboard (`Ctrl+V`, `Alt+V`).
    ChatPasteImage,
    /// Toggle extended thinking (`thinking_enabled`) (`Alt+T`, `PrimaryMod+Shift+T`).
    ChatThinkingToggle,
    /// Open model picker (`Alt+P`, `PrimaryMod+Shift+M`).
    ChatModelPicker,
    /// Navigate to previous history entry (`Up`).
    ChatHistoryPrev,
    /// Navigate to next history entry (`Down`).
    ChatHistoryNext,
    /// Promote active foreground tool/subagent into background `PendingAsync` task (`Ctrl+Shift+B`, `Ctrl+B`).
    TaskBackground,
    /// Queue mid-turn steering directive (`Ctrl+X Enter`).
    ChatQueueSteer,
    /// Enter active or first child subagent session (`Ctrl+X Down`).
    SessionChildEnter,
    /// Cycle to next sibling subagent session (`Ctrl+X Right`, `Alt+]`).
    SessionChildNext,
    /// Cycle to previous sibling subagent session (`Ctrl+X Left`, `Alt+[`).
    SessionChildPrev,
    /// Return from child subagent transcript to parent session (`Ctrl+X Up`).
    SessionParent,
    /// Undo last turn and restore workspace file snapshot (`Ctrl+X U`).
    MessagesUndo,
    /// Redo previously undone turn and workspace file snapshot (`Ctrl+X R`).
    MessagesRedo,
    /// Copy last assistant response or active code block (`Ctrl+X Y`).
    MessagesCopy,
    /// Compact active conversation context window (`Ctrl+X C`).
    SessionCompact,
    /// Open turn timeline and checkpoint selector (`Ctrl+X G`).
    SessionTimeline,

    // --- Confirmation (HITL Approvals) ---
    /// Approve tool call once (`Y`, `Enter`).
    ConfirmYes,
    /// Deny tool call (`N`, `Escape`).
    ConfirmNo,
    /// Always approve tool for session (`A` — locked out when `TurnTaint > Trusted`).
    ConfirmAlways,
    /// Cycle execution mode directly from confirmation prompt (`Shift+Tab`).
    ConfirmCycleMode,
    /// Expand taint provenance explanation (`Ctrl+E`).
    ConfirmExplainTaint,
    /// Focus next approval option (`Tab`, `Down`).
    ConfirmNextOption,
    /// Focus previous approval option (`Up`).
    ConfirmPrevOption,

    // --- Autocomplete ---
    /// Accept highlighted completion candidate (`Tab`, `Enter`).
    AutocompleteAccept,
    /// Dismiss autocomplete menu (`Escape`).
    AutocompleteDismiss,
    /// Select next completion candidate (`Down`, `Ctrl+N`).
    AutocompleteNext,
    /// Select previous completion candidate (`Up`, `Ctrl+P`).
    AutocompletePrev,

    // --- HistorySearch (`Ctrl+R`) ---
    /// Search next older history match (`Ctrl+R`).
    HistorySearchNext,
    /// Search newer history match (`Ctrl+S`).
    HistorySearchPrev,
    /// Accept matched prompt and submit/populate (`Enter`).
    HistorySearchAccept,
    /// Insert matched prompt into buffer for editing (`Tab`).
    HistorySearchInsert,
    /// Cancel reverse history search and restore pre-search draft (`Escape`, `Ctrl+G`).
    HistorySearchCancel,

    // --- DiffAndRewind ---
    /// Rewind mode 1: restore both code and conversation (`1`).
    RewindModeBoth,
    /// Rewind mode 2: restore conversation only (`2`).
    RewindModeConversationOnly,
    /// Rewind mode 3: restore code only via `WorkspaceCheckpointStore` (`3`).
    RewindModeCodeOnly,
    /// Rewind mode 4: summarize from selected node (`4`).
    RewindModeSummarize,
    /// Next file in diff review (`Right`, `L`).
    DiffNextFile,
    /// Previous file in diff review (`Left`, `H`).
    DiffPrevFile,
    /// Next hunk in diff review (`Down`, `J`).
    DiffNextHunk,
    /// Previous hunk in diff review (`Up`, `K`).
    DiffPrevHunk,
    /// Expand all transcript blocks (`Ctrl+E`).
    TranscriptExpandAll,
    /// Close diff/rewind/transcript modal (`Escape`, `Q`).
    DiffClose,

    // --- ModalPicker ---
    /// Move selection down (`Down`, `Ctrl+N`, `J`).
    PickerNext,
    /// Move selection up (`Up`, `Ctrl+P`, `K`).
    PickerPrev,
    /// Confirm selection (`Enter`).
    PickerAccept,
    /// Toggle multi-select checkbox (`Space`).
    PickerToggleSelect,
    /// Remove selected attachment/item (`Backspace`, `Delete`).
    PickerRemoveItem,
    /// Switch to next picker tab (`Tab`, `Right`).
    PickerNextTab,
    /// Switch to previous picker tab (`Shift+Tab`, `Left`).
    PickerPrevTab,
    /// Dismiss modal picker (`Escape`).
    PickerDismiss,
}

impl KeyAction {
    /// Canonical `snake_case` identifier used in `agent.toml` and FFI payloads.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AppInterrupt => "app_interrupt",
            Self::AppExit => "app_exit",
            Self::AppCommandPalette => "app_command_palette",
            Self::AppNewConversation => "app_new_conversation",
            Self::AppSearchConversations => "app_search_conversations",
            Self::AppClearScreen => "app_clear_screen",
            Self::AppToggleTranscript => "app_toggle_transcript",
            Self::AppToggleTodos => "app_toggle_todos",
            Self::AppToggleLeftRail => "app_toggle_left_rail",
            Self::AppToggleRightInspector => "app_toggle_right_inspector",
            Self::AppToggleStudio => "app_toggle_studio",
            Self::AppShortcutsHelp => "app_shortcuts_help",
            Self::AppQuickEntry => "app_quick_entry",
            Self::AppWorkbenchTab1 => "app_workbench_tab_1",
            Self::AppWorkbenchTab2 => "app_workbench_tab_2",
            Self::AppWorkbenchTab3 => "app_workbench_tab_3",
            Self::AppWorkbenchTab4 => "app_workbench_tab_4",
            Self::AppWorkbenchTab5 => "app_workbench_tab_5",
            Self::AppWorkbenchTab6 => "app_workbench_tab_6",
            Self::ChatSubmit => "chat_submit",
            Self::ChatNewline => "chat_newline",
            Self::ChatCancelOrClear => "chat_cancel_or_clear",
            Self::ChatRewindPicker => "chat_rewind_picker",
            Self::ChatCycleMode => "chat_cycle_mode",
            Self::ChatExternalEditor => "chat_external_editor",
            Self::ChatStashPush => "chat_stash_push",
            Self::ChatStashPop => "chat_stash_pop",
            Self::ChatPasteImage => "chat_paste_image",
            Self::ChatThinkingToggle => "chat_thinking_toggle",
            Self::ChatModelPicker => "chat_model_picker",
            Self::ChatHistoryPrev => "chat_history_prev",
            Self::ChatHistoryNext => "chat_history_next",
            Self::TaskBackground => "task_background",
            Self::ChatQueueSteer => "chat_queue_steer",
            Self::SessionChildEnter => "session_child_enter",
            Self::SessionChildNext => "session_child_next",
            Self::SessionChildPrev => "session_child_prev",
            Self::SessionParent => "session_parent",
            Self::MessagesUndo => "messages_undo",
            Self::MessagesRedo => "messages_redo",
            Self::MessagesCopy => "messages_copy",
            Self::SessionCompact => "session_compact",
            Self::SessionTimeline => "session_timeline",
            Self::ConfirmYes => "confirm_yes",
            Self::ConfirmNo => "confirm_no",
            Self::ConfirmAlways => "confirm_always",
            Self::ConfirmCycleMode => "confirm_cycle_mode",
            Self::ConfirmExplainTaint => "confirm_explain_taint",
            Self::ConfirmNextOption => "confirm_next_option",
            Self::ConfirmPrevOption => "confirm_prev_option",
            Self::AutocompleteAccept => "autocomplete_accept",
            Self::AutocompleteDismiss => "autocomplete_dismiss",
            Self::AutocompleteNext => "autocomplete_next",
            Self::AutocompletePrev => "autocomplete_prev",
            Self::HistorySearchNext => "history_search_next",
            Self::HistorySearchPrev => "history_search_prev",
            Self::HistorySearchAccept => "history_search_accept",
            Self::HistorySearchInsert => "history_search_insert",
            Self::HistorySearchCancel => "history_search_cancel",
            Self::RewindModeBoth => "rewind_mode_both",
            Self::RewindModeConversationOnly => "rewind_mode_conversation_only",
            Self::RewindModeCodeOnly => "rewind_mode_code_only",
            Self::RewindModeSummarize => "rewind_mode_summarize",
            Self::DiffNextFile => "diff_next_file",
            Self::DiffPrevFile => "diff_prev_file",
            Self::DiffNextHunk => "diff_next_hunk",
            Self::DiffPrevHunk => "diff_prev_hunk",
            Self::TranscriptExpandAll => "transcript_expand_all",
            Self::DiffClose => "diff_close",
            Self::PickerNext => "picker_next",
            Self::PickerPrev => "picker_prev",
            Self::PickerAccept => "picker_accept",
            Self::PickerToggleSelect => "picker_toggle_select",
            Self::PickerRemoveItem => "picker_remove_item",
            Self::PickerNextTab => "picker_next_tab",
            Self::PickerPrevTab => "picker_prev_tab",
            Self::PickerDismiss => "picker_dismiss",
        }
    }

    /// Parses either a canonical `ferrisLM` action name (`chat_external_editor`) or a Claude Code
    /// `namespace:verb` identifier (`chat:externalEditor`, `app:interrupt`, `confirm:yes`, etc.).
    #[must_use]
    pub fn from_action_id(id: &str) -> Option<Self> {
        let lower = id.trim().to_ascii_lowercase();
        let norm = lower.as_str();
        Self::from_app_or_chat_action_id(norm)
            .or_else(|| Self::from_modal_or_dialog_action_id(norm))
    }

    fn from_app_or_chat_action_id(norm: &str) -> Option<Self> {
        match norm {
            "app_interrupt" | "app:interrupt" => Some(Self::AppInterrupt),
            "app_exit" | "app:exit" => Some(Self::AppExit),
            "app_command_palette" | "app:opencommandpalette" | "app:commandpalette" => {
                Some(Self::AppCommandPalette)
            }
            "app_new_conversation" | "app:newconversation" | "chat:new" => {
                Some(Self::AppNewConversation)
            }
            "app_search_conversations" | "app:search" | "app:searchconversations" => {
                Some(Self::AppSearchConversations)
            }
            "app_clear_screen" | "app:clear" | "app:clearscreen" => Some(Self::AppClearScreen),
            "app_toggle_transcript" | "app:toggletranscript" | "transcript:toggle" => {
                Some(Self::AppToggleTranscript)
            }
            "app_toggle_todos" | "app:toggletodos" => Some(Self::AppToggleTodos),
            "app_toggle_left_rail" | "app:toggleleftrail" => Some(Self::AppToggleLeftRail),
            "app_toggle_right_inspector" | "app:togglerightinspector" => {
                Some(Self::AppToggleRightInspector)
            }
            "app_toggle_studio" | "app:togglestudio" => Some(Self::AppToggleStudio),
            "app_shortcuts_help" | "app:help" | "help:dismiss" => Some(Self::AppShortcutsHelp),
            "app_quick_entry" | "app:quickentry" => Some(Self::AppQuickEntry),
            "app_workbench_tab_1" => Some(Self::AppWorkbenchTab1),
            "app_workbench_tab_2" => Some(Self::AppWorkbenchTab2),
            "app_workbench_tab_3" => Some(Self::AppWorkbenchTab3),
            "app_workbench_tab_4" => Some(Self::AppWorkbenchTab4),
            "app_workbench_tab_5" => Some(Self::AppWorkbenchTab5),
            "app_workbench_tab_6" => Some(Self::AppWorkbenchTab6),

            "chat_submit" | "chat:submit" => Some(Self::ChatSubmit),
            "chat_newline" | "chat:newline" => Some(Self::ChatNewline),
            "chat_cancel_or_clear" | "chat:cancel" | "chat:clearinput" => {
                Some(Self::ChatCancelOrClear)
            }
            "chat_rewind_picker" | "chat:rewind" | "messageselector:open" => {
                Some(Self::ChatRewindPicker)
            }
            "chat_cycle_mode" | "chat:cyclemode" => Some(Self::ChatCycleMode),
            "chat_external_editor" | "chat:externaleditor" => Some(Self::ChatExternalEditor),
            "chat_stash_push" | "chat:stash" => Some(Self::ChatStashPush),
            "chat_stash_pop" | "chat:popstash" => Some(Self::ChatStashPop),
            "chat_paste_image" | "chat:imagepaste" | "chat:pasteimage" => {
                Some(Self::ChatPasteImage)
            }
            "chat_thinking_toggle" | "chat:thinkingtoggle" => Some(Self::ChatThinkingToggle),
            "chat_model_picker" | "chat:modelpicker" => Some(Self::ChatModelPicker),
            "chat_history_prev" | "chat:historyprev" | "history:previous" => {
                Some(Self::ChatHistoryPrev)
            }
            "chat_history_next" | "chat:historynext" | "history:next" => {
                Some(Self::ChatHistoryNext)
            }
            "task_background" | "task:background" | "task:backgroundtask" => {
                Some(Self::TaskBackground)
            }
            "chat_queue_steer" | "chat:queuesubmit" | "chat:queuesteer" => {
                Some(Self::ChatQueueSteer)
            }
            "session_child_enter"
            | "session:childenter"
            | "session:childfirst"
            | "session:child_enter" => Some(Self::SessionChildEnter),
            "session_child_next" | "session:childnext" | "session:childcycle"
            | "session:child_next" => Some(Self::SessionChildNext),
            "session_child_prev"
            | "session:childprev"
            | "session:childcyclereverse"
            | "session:child_prev" => Some(Self::SessionChildPrev),
            "session_parent" | "session:parent" => Some(Self::SessionParent),
            "messages_undo" | "messages:undo" | "chat:undo" => Some(Self::MessagesUndo),
            "messages_redo" | "messages:redo" | "chat:redo" => Some(Self::MessagesRedo),
            "messages_copy" | "messages:copy" | "chat:copy" => Some(Self::MessagesCopy),
            "session_compact" | "session:compact" | "chat:compact" => Some(Self::SessionCompact),
            "session_timeline" | "session:timeline" | "chat:timeline" => {
                Some(Self::SessionTimeline)
            }
            _ => None,
        }
    }

    fn from_modal_or_dialog_action_id(norm: &str) -> Option<Self> {
        match norm {
            "confirm_yes" | "confirm:yes" => Some(Self::ConfirmYes),
            "confirm_no" | "confirm:no" => Some(Self::ConfirmNo),
            "confirm_always" | "confirm:always" => Some(Self::ConfirmAlways),
            "confirm_cycle_mode" | "confirm:cyclemode" => Some(Self::ConfirmCycleMode),
            "confirm_explain_taint" | "confirm:explaintaint" | "confirm:toggleexplanation" => {
                Some(Self::ConfirmExplainTaint)
            }
            "confirm_next_option" | "confirm:next" | "confirm:nextfield" => {
                Some(Self::ConfirmNextOption)
            }
            "confirm_prev_option" | "confirm:previous" | "confirm:prevfield" => {
                Some(Self::ConfirmPrevOption)
            }

            "autocomplete_accept" | "autocomplete:accept" => Some(Self::AutocompleteAccept),
            "autocomplete_dismiss" | "autocomplete:dismiss" => Some(Self::AutocompleteDismiss),
            "autocomplete_next" | "autocomplete:next" => Some(Self::AutocompleteNext),
            "autocomplete_prev" | "autocomplete:previous" => Some(Self::AutocompletePrev),

            "history_search_next" | "historysearch:next" => Some(Self::HistorySearchNext),
            "history_search_prev" | "historysearch:previous" => Some(Self::HistorySearchPrev),
            "history_search_accept" | "historysearch:accept" => Some(Self::HistorySearchAccept),
            "history_search_insert" | "historysearch:insert" => Some(Self::HistorySearchInsert),
            "history_search_cancel" | "historysearch:cancel" | "historysearch:dismiss" => {
                Some(Self::HistorySearchCancel)
            }

            "rewind_mode_both" => Some(Self::RewindModeBoth),
            "rewind_mode_conversation_only" => Some(Self::RewindModeConversationOnly),
            "rewind_mode_code_only" => Some(Self::RewindModeCodeOnly),
            "rewind_mode_summarize" => Some(Self::RewindModeSummarize),
            "diff_next_file" | "diff:nextfile" => Some(Self::DiffNextFile),
            "diff_prev_file" | "diff:previousfile" => Some(Self::DiffPrevFile),
            "diff_next_hunk" | "diff:scrollup" | "diff:nexthunk" => Some(Self::DiffNextHunk),
            "diff_prev_hunk" | "diff:scrolldown" | "diff:prevhunk" => Some(Self::DiffPrevHunk),
            "transcript_expand_all" | "transcript:expandall" => Some(Self::TranscriptExpandAll),
            "diff_close" | "diff:close" | "diff:dismiss" | "transcript:exit" => {
                Some(Self::DiffClose)
            }

            "picker_next" | "select:next" | "settings:next" | "modelpicker:next"
            | "themepicker:next" | "plugin:next" => Some(Self::PickerNext),
            "picker_prev"
            | "select:previous"
            | "settings:previous"
            | "modelpicker:previous"
            | "themepicker:previous"
            | "plugin:previous" => Some(Self::PickerPrev),
            "picker_accept" | "select:accept" | "settings:accept" | "modelpicker:accept"
            | "themepicker:accept" => Some(Self::PickerAccept),
            "picker_toggle_select" | "select:toggle" | "confirm:toggle" | "plugin:toggle" => {
                Some(Self::PickerToggleSelect)
            }
            "picker_remove_item" | "attachments:remove" => Some(Self::PickerRemoveItem),
            "picker_next_tab" | "tabs:next" => Some(Self::PickerNextTab),
            "picker_prev_tab" | "tabs:previous" => Some(Self::PickerPrevTab),
            "picker_dismiss" | "select:cancel" | "select:dismiss" | "settings:close" => {
                Some(Self::PickerDismiss)
            }
            _ => None,
        }
    }

    /// Human-readable label displayed in `ShortcutsHelpDialog` and `/keybindings`.
    #[must_use]
    pub const fn human_label(self) -> &'static str {
        match self {
            Self::AppInterrupt => "Interrupt tool or cancel turn (double-press to exit)",
            Self::AppExit => "Exit session (when input is empty)",
            Self::AppCommandPalette => "Open Command Palette",
            Self::AppNewConversation => "Start new conversation",
            Self::AppSearchConversations => "Search conversations & transcript",
            Self::AppClearScreen => "Clear terminal screen",
            Self::AppToggleTranscript => "Toggle compact/verbose tool & thinking output",
            Self::AppToggleTodos => "Toggle task & TODO list",
            Self::AppToggleLeftRail => "Toggle left conversation drawer",
            Self::AppToggleRightInspector => "Toggle right workbench inspector",
            Self::AppToggleStudio => "Toggle Micro-App Studio",
            Self::AppShortcutsHelp => "Show keyboard shortcuts reference",
            Self::AppQuickEntry => "Open floating quick-entry prompt",
            Self::AppWorkbenchTab1 => "Open Studio tab",
            Self::AppWorkbenchTab2 => "Open Files tab",
            Self::AppWorkbenchTab3 => "Open Diff Review tab",
            Self::AppWorkbenchTab4 => "Open Timeline tab",
            Self::AppWorkbenchTab5 => "Open Swarm tab",
            Self::AppWorkbenchTab6 => "Open Telemetry tab",
            Self::ChatSubmit => "Submit prompt",
            Self::ChatNewline => "Insert newline",
            Self::ChatCancelOrClear => "Cancel active generation or clear draft",
            Self::ChatRewindPicker => "Open 4-way conversation & code rewind picker",
            Self::ChatCycleMode => "Cycle execution mode (Standard / Plan / Yolo)",
            Self::ChatExternalEditor => "Edit prompt in external $EDITOR",
            Self::ChatStashPush => "Stash current prompt draft",
            Self::ChatStashPop => "Pop stashed prompt draft",
            Self::ChatPasteImage => "Paste image from clipboard",
            Self::ChatThinkingToggle => "Toggle extended thinking mode",
            Self::ChatModelPicker => "Open model selector",
            Self::ChatHistoryPrev => "Previous prompt in history",
            Self::ChatHistoryNext => "Next prompt in history",
            Self::TaskBackground => "Detach foreground tool/subagent to background task",
            Self::ChatQueueSteer => "Queue mid-turn steering directive",
            Self::SessionChildEnter => "Enter active or first child subagent session",
            Self::SessionChildNext => "Cycle to next sibling subagent session",
            Self::SessionChildPrev => "Cycle to previous sibling subagent session",
            Self::SessionParent => "Return from child subagent to parent session",
            Self::MessagesUndo => "Undo last turn and restore workspace snapshot",
            Self::MessagesRedo => "Redo undone turn and restore workspace snapshot",
            Self::MessagesCopy => "Copy last assistant response or code block",
            Self::SessionCompact => "Compact active conversation context window",
            Self::SessionTimeline => "Open session turn timeline and rewind picker",
            Self::ConfirmYes => "Approve tool execution once",
            Self::ConfirmNo => "Deny tool execution",
            Self::ConfirmAlways => "Approve tool for entire session (when untainted)",
            Self::ConfirmCycleMode => "Cycle execution mode from approval prompt",
            Self::ConfirmExplainTaint => "Inspect taint provenance & policy explanation",
            Self::ConfirmNextOption => "Next approval option",
            Self::ConfirmPrevOption => "Previous approval option",
            Self::AutocompleteAccept => "Accept selected completion",
            Self::AutocompleteDismiss => "Dismiss completion menu",
            Self::AutocompleteNext => "Next completion candidate",
            Self::AutocompletePrev => "Previous completion candidate",
            Self::HistorySearchNext => "Previous matching prompt (reverse search)",
            Self::HistorySearchPrev => "Next matching prompt (forward search)",
            Self::HistorySearchAccept => "Accept matched prompt",
            Self::HistorySearchInsert => "Insert matched prompt into composer",
            Self::HistorySearchCancel => "Cancel history search",
            Self::RewindModeBoth => "Rewind both code and conversation",
            Self::RewindModeConversationOnly => "Rewind conversation only",
            Self::RewindModeCodeOnly => "Rewind workspace code only",
            Self::RewindModeSummarize => "Summarize trajectory from selected point",
            Self::DiffNextFile => "Next file in diff view",
            Self::DiffPrevFile => "Previous file in diff view",
            Self::DiffNextHunk => "Next diff hunk",
            Self::DiffPrevHunk => "Previous diff hunk",
            Self::TranscriptExpandAll => "Expand all folded blocks",
            Self::DiffClose => "Close diff or rewind inspector",
            Self::PickerNext => "Move selection down",
            Self::PickerPrev => "Move selection up",
            Self::PickerAccept => "Confirm selection",
            Self::PickerToggleSelect => "Toggle item selection",
            Self::PickerRemoveItem => "Remove selected attachment/item",
            Self::PickerNextTab => "Next tab",
            Self::PickerPrevTab => "Previous tab",
            Self::PickerDismiss => "Dismiss dialog",
        }
    }
}

impl fmt::Display for KeyAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl KeyAction {
    /// Default `<leader>` (`Ctrl+X`) and `Alt+[` / `Alt+]` chord specifications for `L133.A.1`
    /// subagent tree navigation, undo/redo, copy, compact, and timeline actions.
    pub const EXTENDED_CHAT_DEFAULT_SPECS: &'static [(Self, &'static [&'static str])] = &[
        (Self::SessionChildEnter, &["ctrl+x down"]),
        (Self::SessionChildNext, &["ctrl+x right", "alt+]"]),
        (Self::SessionChildPrev, &["ctrl+x left", "alt+["]),
        (Self::SessionParent, &["ctrl+x up"]),
        (Self::MessagesUndo, &["ctrl+x u"]),
        (Self::MessagesRedo, &["ctrl+x r"]),
        (Self::MessagesCopy, &["ctrl+x y"]),
        (Self::SessionCompact, &["ctrl+x c"]),
        (Self::SessionTimeline, &["ctrl+x g"]),
    ];

    /// Applies [`Self::EXTENDED_CHAT_DEFAULT_SPECS`] into `config.chat` for any action that does not
    /// already have an explicit user override in `config.chat`.
    pub fn apply_extended_default_specs(config: &mut super::KeybindingConfig) {
        for &(action, raw_chords) in Self::EXTENDED_CHAT_DEFAULT_SPECS {
            let key = action.as_str();
            if !config.chat.contains_key(key) {
                let spec = if let [single] = raw_chords {
                    super::ChordBindingSpec::Single((*single).to_owned())
                } else {
                    super::ChordBindingSpec::Multiple(
                        raw_chords.iter().map(|s| (*s).to_owned()).collect(),
                    )
                };
                config.chat.insert(key.to_owned(), spec);
            }
        }
    }
}
