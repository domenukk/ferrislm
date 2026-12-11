#![forbid(unsafe_code)]
//! Unified Keyboard Interaction & Keybindings Engine (`flm-chat::interaction`, `Track L84.J.2`).
//!
//! Shares 100% of stateful chord resolution, context priority evaluation (`Confirmation` >
//! `Autocomplete` > `HistorySearch` > `DiffAndRewind` > `ModalPicker` > `Chat` > `Global`),
//! multiline composer editing, prompt stashing (`Ctrl+S`/`Ctrl+U`), reverse history search
//! (`Ctrl+R`), slash/`@file` completion, and taint-aware HITL confirmation locks across CLI,
//! TUI, Flutter Desktop/Mobile, and Web.

pub mod buffer;
pub mod clock;
pub mod dispatch;

use std::sync::Arc;

pub use buffer::{
    CompletionCandidate, CompletionEngine, PromptStashStack, ReverseHistorySearchState,
    SharedComposerBuffer, needs_multiline_continuation,
};
pub use clock::{MonotonicClock, SimulatedClock, SystemMonotonicClock};
use flm_config::{
    KeyAction, KeyCodeName, KeyContext, KeyHostPlatform, KeyModifiers, KeybindingConfig, Keystroke,
    KeystrokeChord, SessionExecutionMode,
};
use serde::{Deserialize, Serialize};

use crate::prompt_history::PromptHistoryState;

/// Dynamic taint level of the active turn used to enforce HITL confirmation locks (`user_control_plane.md` §11.4).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum InteractionTurnTaint {
    /// Untainted turn containing only trusted user input and trusted local files.
    #[default]
    Trusted,
    /// Tainted by external tool output or network metadata.
    ExternalInputTainted,
    /// Tainted by untrusted web/repository content (`UntrustedContentTainted`).
    UntrustedContentTainted,
}

impl InteractionTurnTaint {
    /// Returns `true` if `self > Self::Trusted`, locking out `ConfirmAlways` (`a`) and `Yolo` mode elevation.
    #[must_use]
    pub const fn is_tainted(self) -> bool {
        !matches!(self, Self::Trusted)
    }
}

/// Modal editing state when `KeybindingConfig::vim_mode` is enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VimEditMode {
    /// Standard character insertion mode (`INSERT`).
    #[default]
    Insert,
    /// Modal navigation/editing mode (`NORMAL`).
    Normal,
}

/// Strongly-typed side-effect emitted by [`InteractionEngine::handle_keystroke`] or [`InteractionEngine::dispatch_action`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InteractionEffect {
    /// Keystroke was absorbed as the first step of a 2-step chord prefix (e.g. `ctrl+x` waiting for `ctrl+e`).
    ChordPending {
        /// Pending prefix keystroke string (e.g. `"ctrl+x"`).
        prefix: String,
    },
    /// Buffer or cursor state mutated locally inside [`SharedComposerBuffer`].
    BufferMutated {
        /// Updated composer UTF-8 text.
        text: String,
        /// Updated cursor byte offset.
        cursor_byte: usize,
    },
    /// User submitted the active prompt (`Enter` when `needs_multiline_continuation` is `false`).
    SubmitPrompt {
        /// Submitted prompt string.
        prompt: String,
    },
    /// User queued a mid-turn steering directive (`Ctrl+X Enter`).
    QueueSteeringPrompt {
        /// Queued steering prompt string.
        prompt: String,
    },
    /// Request the host frontend to launch `$VISUAL` / `$EDITOR` (CLI) or the expanded Markdown modal (GUI) (`Ctrl+G` / `Ctrl+X Ctrl+E`).
    OpenExternalEditor {
        /// Current composer draft to seed into the temporary file / modal.
        draft: String,
        /// Current cursor byte offset.
        cursor_byte: usize,
    },
    /// Current draft was pushed onto [`PromptStashStack`] (`Ctrl+S`).
    DraftStashed {
        /// Number of drafts now on the stash stack.
        stash_depth: usize,
    },
    /// Most recent draft was popped from [`PromptStashStack`] (`Ctrl+U`).
    DraftPopped {
        /// Restored draft text.
        text: String,
        /// Restored cursor byte offset.
        cursor_byte: usize,
    },
    /// Session execution mode cycled (`Shift+Tab`).
    ExecutionModeCycled {
        /// New active [`SessionExecutionMode`].
        new_mode: SessionExecutionMode,
    },
    /// Foreground tool or subagent promoted to background `PendingAsync` task (`Ctrl+Shift+B` / `Ctrl+B`).
    PromoteForegroundToBackground,
    /// Two-stage `Ctrl+C` interrupt: stage 1 cancels active tool call, stage 2 cancels turn.
    InterruptStage {
        /// `1` = cancel active tool call, `2` = cancel active turn.
        stage: u8,
    },
    /// Immediate application exit (`Ctrl+D` on empty buffer or double-`Ctrl+C` within `2000ms` when idle).
    ExitApplication,
    /// Open 4-way `/rewind` message & checkpoint picker (`Escape Escape` `< 400ms`).
    OpenRewindPicker,
    /// Execute a 4-way rewind action (`1`..`4` in `DiffAndRewind`).
    ExecuteRewindMode {
        /// Rewind mode (`1` = both, `2` = conversation only, `3` = code only, `4` = summarize).
        mode: u8,
    },
    /// HITL confirmation decision (`ConfirmYes`, `ConfirmNo`, `ConfirmAlways`).
    ConfirmationDecision {
        /// Approved (`true`) or denied (`false`).
        approved: bool,
        /// Whether session-wide `ConfirmAlways` was granted (always `false` when `TurnTaint > Trusted`).
        remember_for_session: bool,
    },
    /// Action was blocked by the taint-aware HITL security gate (`TurnTaint > Trusted`).
    TaintSafetyLocked {
        /// Blocked [`KeyAction`].
        action: KeyAction,
        /// Explanation surfaced in the UI/CLI banner.
        reason: String,
    },
    /// Generic UI/TUI host action (`AppCommandPalette`, `AppShortcutsHelp`, `AppToggleLeftRail`, etc.).
    HostUiAction {
        /// Dispatched canonical [`KeyAction`].
        action: KeyAction,
    },
    /// 400ms `<leader>` (`Ctrl+X`) Which-Key chord hint overlay shown (`L133.A.1`).
    WhichKeyOverlayShown {
        /// Structured Which-Key chord hint overlay payload.
        overlay: WhichKeyOverlay,
    },
    /// Keystroke did not match any binding or editable context.
    Unhandled,
}

/// Delay in milliseconds (`400ms`) after pressing `<leader>` (`Ctrl+X`) before the Which-Key chord hint overlay appears (`L133.A.1`).
pub const WHICH_KEY_LEADER_DELAY_MS: u64 = 400;

/// Single chord hint item inside a [`WhichKeyOverlay`] (`L133.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhichKeyHintItem {
    /// Second-step keystroke string (e.g. `"down"`, `"right"`, `"left"`, `"up"`, `"u"`, `"r"`, `"y"`, `"c"`, `"g"`).
    pub key_suffix: String,
    /// Full 2-step chord string (e.g. `"ctrl+x u"`).
    pub full_chord: String,
    /// Target [`KeyAction`].
    pub action: KeyAction,
    /// Human-readable description label.
    pub label: String,
}

/// 400ms `<leader>` (`Ctrl+X`) Which-Key chord hint overlay state (`L133.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhichKeyOverlay {
    /// Active leader prefix string (e.g. `"ctrl+x"`).
    pub leader_prefix: String,
    /// Elapsed milliseconds since the leader prefix was pressed.
    pub elapsed_ms: u64,
    /// Configured delay threshold (`400ms` default) before showing the overlay.
    pub delay_ms: u64,
    /// Candidate second-step chord bindings reachable from `leader_prefix`.
    pub hints: Vec<WhichKeyHintItem>,
}

/// DTO entry describing a single resolved keybinding for `flm-ffi`, Web, and `/keybindings`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeybindingEntryDto {
    /// Canonical context name (`"global"`, `"chat"`, `"confirmation"`, etc.).
    pub context: KeyContext,
    /// Canonical action identifier (`"app_command_palette"`, `"chat_external_editor"`, etc.).
    pub action: KeyAction,
    /// Human-readable description for `ShortcutsHelpDialog` and `/keybindings`.
    pub label: String,
    /// Resolved platform chord strings (e.g. `["meta+k"]` on macOS or `["ctrl+k"]` on Linux/CLI).
    pub chords: Vec<String>,
}

/// Default delay (`400 ms`) after pressing a 2-step `<leader>` prefix (`Ctrl+X`) before displaying
/// the transient Which-Key chord hint bar (`user_control_plane.md` §11.6).
pub const DEFAULT_WHICH_KEY_DELAY_MS: u64 = 400;

/// Single entry in the transient Which-Key chord hint overlay (`Ctrl+X` leader or `?` on empty prompt).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhichKeyHintDto {
    /// Second-step key or full chord label (e.g. `"down"`, `"u"`, `"r"`, `"e"`).
    pub key: String,
    /// Target [`KeyAction`].
    pub action: KeyAction,
    /// Human-readable description of the action.
    pub label: String,
}

/// Snapshot of all resolved keybindings across all 7 contexts for a target [`KeyHostPlatform`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeybindingsSnapshot {
    /// Target platform used to resolve `PrimaryMod`.
    pub platform: KeyHostPlatform,
    /// Whether modal Vim editing is enabled.
    pub vim_mode: bool,
    /// Resolved entries ordered by context priority and action.
    pub entries: Vec<KeybindingEntryDto>,
}

/// Deterministic 1-step and 2-step chord state machine with configurable timeout and double-tap window.
#[derive(Debug, Clone)]
pub struct KeyChordStateMachine {
    pending_prefix: Option<(Keystroke, u64)>,
    last_escape_ms: Option<u64>,
    chord_timeout_ms: u64,
    double_tap_window_ms: u64,
}

impl KeyChordStateMachine {
    /// Creates a new [`KeyChordStateMachine`] from `cfg`.
    #[must_use]
    pub const fn new(chord_timeout_ms: u64, double_tap_window_ms: u64) -> Self {
        Self {
            pending_prefix: None,
            last_escape_ms: None,
            chord_timeout_ms,
            double_tap_window_ms,
        }
    }

    /// Returns the currently pending 2-step chord prefix, if still within `chord_timeout_ms`.
    #[must_use]
    pub const fn active_prefix(&self, now_ms: u64) -> Option<Keystroke> {
        if let Some((prefix, ts)) = self.pending_prefix
            && now_ms.saturating_sub(ts) <= self.chord_timeout_ms
        {
            return Some(prefix);
        }
        None
    }

    /// Returns the currently pending 2-step chord prefix and elapsed milliseconds (`now_ms - ts`),
    /// if still within `chord_timeout_ms`.
    #[must_use]
    pub const fn active_prefix_with_elapsed(&self, now_ms: u64) -> Option<(Keystroke, u64)> {
        if let Some((prefix, ts)) = self.pending_prefix {
            let elapsed = now_ms.saturating_sub(ts);
            if elapsed <= self.chord_timeout_ms {
                return Some((prefix, elapsed));
            }
        }
        None
    }

    /// Clears any pending chord state.
    pub const fn reset(&mut self) {
        self.pending_prefix = None;
        self.last_escape_ms = None;
    }
}

/// Unified stateful keyboard interaction engine shared by CLI, TUI, Flutter Desktop/Mobile, and Web.
pub struct InteractionEngine {
    config: KeybindingConfig,
    platform: KeyHostPlatform,
    clock: Arc<dyn MonotonicClock>,
    chord_machine: KeyChordStateMachine,
    /// Shared multiline composer buffer.
    pub buffer: SharedComposerBuffer,
    /// Draft-preserving prompt history navigator.
    pub history: PromptHistoryState,
    /// Prompt stash stack (`Ctrl+S` / `Ctrl+U`).
    pub stash: PromptStashStack,
    /// Interactive reverse history search (`Ctrl+R`).
    pub history_search: ReverseHistorySearchState,
    /// Slash command & `@file` completion engine.
    pub completions: CompletionEngine,
    /// Active modal contexts (implicitly always includes `Chat` and `Global`).
    modal_contexts: Vec<KeyContext>,
    /// Current session execution mode (`Standard`, `PlanReadOnly`, `Yolo`, `Anonymous`).
    execution_mode: SessionExecutionMode,
    /// Current dynamic taint level of the active turn.
    turn_taint: InteractionTurnTaint,
    /// Current modal Vim editing mode (`Insert` vs `Normal`).
    vim_mode_state: VimEditMode,
    /// Whether a turn is actively streaming.
    turn_in_progress: bool,
    /// Whether a foreground tool call is currently running inside the active turn.
    foreground_tool_running: bool,
    /// Timestamp (`ms`) of the most recent `Ctrl+C` press for two-stage interrupt / force-exit.
    last_sigint_ms: Option<u64>,
}

impl std::fmt::Debug for InteractionEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InteractionEngine")
            .field("platform", &self.platform)
            .field("execution_mode", &self.execution_mode)
            .field("turn_taint", &self.turn_taint)
            .field("vim_mode_state", &self.vim_mode_state)
            .field("turn_in_progress", &self.turn_in_progress)
            .field("foreground_tool_running", &self.foreground_tool_running)
            .finish_non_exhaustive()
    }
}

impl InteractionEngine {
    /// Creates a new [`InteractionEngine`] with the given [`KeybindingConfig`], [`KeyHostPlatform`], and [`MonotonicClock`].
    #[must_use]
    pub fn new(
        mut config: KeybindingConfig,
        platform: KeyHostPlatform,
        clock: Arc<dyn MonotonicClock>,
    ) -> Self {
        KeyAction::apply_extended_default_specs(&mut config);
        let chord_machine =
            KeyChordStateMachine::new(config.chord_timeout_ms, config.double_tap_window_ms);
        Self {
            config,
            platform,
            clock,
            chord_machine,
            buffer: SharedComposerBuffer::new(),
            history: PromptHistoryState::new(),
            stash: PromptStashStack::new(),
            history_search: ReverseHistorySearchState::default(),
            completions: CompletionEngine::with_default_slash_catalog(),
            modal_contexts: Vec::new(),
            execution_mode: SessionExecutionMode::Standard,
            turn_taint: InteractionTurnTaint::Trusted,
            vim_mode_state: VimEditMode::Insert,
            turn_in_progress: false,
            foreground_tool_running: false,
            last_sigint_ms: None,
        }
    }

    /// Hot-reloads the [`KeybindingConfig`] without losing composer buffer, history, or stash state.
    pub fn update_config(&mut self, mut config: KeybindingConfig) {
        KeyAction::apply_extended_default_specs(&mut config);
        self.chord_machine =
            KeyChordStateMachine::new(config.chord_timeout_ms, config.double_tap_window_ms);
        if !config.vim_mode {
            self.vim_mode_state = VimEditMode::Insert;
        }
        self.config = config;
    }

    /// Returns a reference to the active [`KeybindingConfig`].
    #[must_use]
    pub const fn config(&self) -> &KeybindingConfig {
        &self.config
    }

    /// Returns the current [`SessionExecutionMode`].
    #[must_use]
    pub const fn execution_mode(&self) -> SessionExecutionMode {
        self.execution_mode
    }

    /// Sets the current [`SessionExecutionMode`].
    pub const fn set_execution_mode(&mut self, mode: SessionExecutionMode) {
        self.execution_mode = mode;
    }

    /// Returns the current [`InteractionTurnTaint`].
    #[must_use]
    pub const fn turn_taint(&self) -> InteractionTurnTaint {
        self.turn_taint
    }

    /// Updates the current [`InteractionTurnTaint`].
    pub const fn set_turn_taint(&mut self, taint: InteractionTurnTaint) {
        self.turn_taint = taint;
    }

    /// Returns the current [`VimEditMode`].
    #[must_use]
    pub const fn vim_mode_state(&self) -> VimEditMode {
        self.vim_mode_state
    }

    /// Updates whether a turn and/or foreground tool call is currently running.
    pub const fn set_turn_activity(
        &mut self,
        turn_in_progress: bool,
        foreground_tool_running: bool,
    ) {
        self.turn_in_progress = turn_in_progress;
        self.foreground_tool_running = foreground_tool_running;
    }

    /// Pushes or activates a modal [`KeyContext`] (`Confirmation`, `DiffAndRewind`, `ModalPicker`).
    pub fn activate_context(&mut self, context: KeyContext) {
        if !self.modal_contexts.contains(&context) {
            self.modal_contexts.push(context);
        }
    }

    /// Deactivates a modal [`KeyContext`].
    pub fn deactivate_context(&mut self, context: KeyContext) {
        self.modal_contexts.retain(|&c| c != context);
    }

    /// Computes the ordered list of currently active [`KeyContext`]s in strict priority order (`1..=7`).
    #[must_use]
    pub fn active_contexts_by_priority(&self) -> Vec<KeyContext> {
        let mut active = Vec::with_capacity(7);
        if self.modal_contexts.contains(&KeyContext::Confirmation) {
            active.push(KeyContext::Confirmation);
        }
        if self.completions.is_open() || self.modal_contexts.contains(&KeyContext::Autocomplete) {
            active.push(KeyContext::Autocomplete);
        }
        if self.history_search.active || self.modal_contexts.contains(&KeyContext::HistorySearch) {
            active.push(KeyContext::HistorySearch);
        }
        if self.modal_contexts.contains(&KeyContext::DiffAndRewind) {
            active.push(KeyContext::DiffAndRewind);
        }
        if self.modal_contexts.contains(&KeyContext::ModalPicker) {
            active.push(KeyContext::ModalPicker);
        }
        active.push(KeyContext::Chat);
        active.push(KeyContext::Global);
        active
    }

    /// Builds a complete [`KeybindingsSnapshot`] for `self.platform` (`ShortcutsHelpDialog`, `/keybindings`, FFI).
    #[must_use]
    pub fn snapshot(&self) -> KeybindingsSnapshot {
        let mut entries = Vec::new();
        for &context in KeyContext::ALL_BY_PRIORITY {
            for (action, chords) in self.config.resolved_action_chords(context, self.platform) {
                entries.push(KeybindingEntryDto {
                    context,
                    action,
                    label: action.human_label().to_owned(),
                    chords: chords.into_iter().map(|c| c.to_string()).collect(),
                });
            }
        }
        KeybindingsSnapshot {
            platform: self.platform,
            vim_mode: self.config.vim_mode,
            entries,
        }
    }

    /// Processes a normalized [`Keystroke`] through the chord state machine, context stack,
    /// taint-aware confirmation gate, and composer buffer.
    pub fn handle_keystroke(&mut self, raw_keystroke: Keystroke) -> InteractionEffect {
        let now_ms = self.clock.now_ms();
        let stroke = raw_keystroke.resolve_for_platform(self.platform);

        if let Some(effect) = self.try_resolve_chord_keystroke(stroke, now_ms) {
            return effect;
        }

        // Check Ctrl+R entry into HistorySearch when in Chat context
        if stroke.modifiers.ctrl()
            && !stroke.modifiers.alt()
            && !stroke.modifiers.meta()
            && stroke.code == KeyCodeName::Char('r')
        {
            self.history_search
                .begin(self.buffer.text(), self.buffer.cursor_byte(), &self.history);
            if let Some(matched) = self.history_search.matched_text(&self.history) {
                let matched_owned = matched.to_owned();
                self.buffer.set_text(matched_owned, None);
            }
            return InteractionEffect::BufferMutated {
                text: self.buffer.text().to_owned(),
                cursor_byte: self.buffer.cursor_byte(),
            };
        }

        // If HistorySearch is active, route printable characters & Backspace to incremental search query
        if self.history_search.active {
            match stroke.code {
                KeyCodeName::Char(ch) if !stroke.modifiers.ctrl() && !stroke.modifiers.meta() => {
                    if let Some(matched) = self.history_search.push_query_char(ch, &self.history) {
                        self.buffer.set_text(matched, None);
                    }
                    return InteractionEffect::BufferMutated {
                        text: self.buffer.text().to_owned(),
                        cursor_byte: self.buffer.cursor_byte(),
                    };
                }
                KeyCodeName::Backspace => {
                    if let Some(matched) = self.history_search.backspace_query(&self.history) {
                        self.buffer.set_text(matched, None);
                    }
                    return InteractionEffect::BufferMutated {
                        text: self.buffer.text().to_owned(),
                        cursor_byte: self.buffer.cursor_byte(),
                    };
                }
                _ => {}
            }
        }

        // Pressing `?` on an empty composer buffer opens the Which-Key / Shortcuts Help overlay
        if stroke.code == KeyCodeName::Char('?')
            && stroke.modifiers == KeyModifiers::default()
            && self.buffer.is_empty()
            && !self.completions.is_open()
        {
            return self.dispatch_action(KeyAction::AppShortcutsHelp);
        }

        // Handle Vim Normal mode navigation & transitions when `vim_mode` is enabled
        if self.config.vim_mode && self.vim_mode_state == VimEditMode::Normal {
            return self.handle_vim_normal_keystroke(stroke);
        }

        // Standard composer buffer editing (Insert mode)
        self.handle_composer_editing_keystroke(stroke)
    }

    fn try_resolve_chord_keystroke(
        &mut self,
        stroke: Keystroke,
        now_ms: u64,
    ) -> Option<InteractionEffect> {
        let single_chord = KeystrokeChord {
            steps: vec![stroke],
        };
        if single_chord.is_reserved_ctrl_c() {
            self.chord_machine.reset();
            return Some(self.dispatch_action(KeyAction::AppInterrupt));
        }
        if single_chord.is_reserved_ctrl_d() && self.buffer.is_empty() && !self.turn_in_progress {
            self.chord_machine.reset();
            return Some(self.dispatch_action(KeyAction::AppExit));
        }

        // Check if `Escape Escape` double-tap window (`< double_tap_window_ms`) triggered
        if stroke.code == KeyCodeName::Escape
            && stroke.modifiers == KeyModifiers::default()
            && let Some(prev_esc_ms) = self.chord_machine.last_escape_ms
            && now_ms.saturating_sub(prev_esc_ms) <= self.chord_machine.double_tap_window_ms
        {
            let double_esc = KeystrokeChord {
                steps: vec![stroke, stroke],
            };
            for ctx in self.active_contexts_by_priority() {
                let map = self.config.resolved_chord_map(ctx, self.platform);
                if let Some(&action) = map.get(&double_esc) {
                    self.chord_machine.reset();
                    return Some(self.dispatch_action(action));
                }
            }
        }

        // Check if there is an active 2-step chord prefix
        if let Some(prefix) = self.chord_machine.active_prefix(now_ms) {
            self.chord_machine.pending_prefix = None;
            let two_step = KeystrokeChord {
                steps: vec![prefix, stroke],
            };
            for ctx in self.active_contexts_by_priority() {
                let map = self.config.resolved_chord_map(ctx, self.platform);
                if let Some(&action) = map.get(&two_step) {
                    return Some(self.dispatch_action(action));
                }
            }
        }

        // Check if `stroke` is the first step of any configured 2-step chord in active contexts
        if stroke.code != KeyCodeName::Escape {
            let mut is_two_step_prefix = false;
            for ctx in self.active_contexts_by_priority() {
                let map = self.config.resolved_chord_map(ctx, self.platform);
                if map
                    .keys()
                    .any(|chord| chord.steps.len() == 2 && chord.steps.first() == Some(&stroke))
                {
                    is_two_step_prefix = true;
                    break;
                }
            }
            if is_two_step_prefix {
                self.chord_machine.pending_prefix = Some((stroke, now_ms));
                return Some(InteractionEffect::ChordPending {
                    prefix: stroke.to_string(),
                });
            }
        } else if stroke.modifiers == KeyModifiers::default() {
            self.chord_machine.last_escape_ms = Some(now_ms);
        }

        for ctx in self.active_contexts_by_priority() {
            let map = self.config.resolved_chord_map(ctx, self.platform);
            if let Some(&action) = map.get(&single_chord) {
                return Some(self.dispatch_action(action));
            }
        }
        None
    }

    pub(super) fn handle_vim_normal_keystroke(&mut self, stroke: Keystroke) -> InteractionEffect {
        if stroke.modifiers != KeyModifiers::default() {
            return InteractionEffect::Unhandled;
        }
        match stroke.code {
            KeyCodeName::Char('i') => {
                self.vim_mode_state = VimEditMode::Insert;
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Char('a') => {
                self.buffer.move_right();
                self.vim_mode_state = VimEditMode::Insert;
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Char('h') | KeyCodeName::Left => {
                self.buffer.move_left();
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Char('l') | KeyCodeName::Right => {
                self.buffer.move_right();
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Char('0') | KeyCodeName::Home => {
                self.buffer.move_home();
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Char('$') | KeyCodeName::End => {
                self.buffer.move_end();
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Char('x') => {
                self.buffer.delete_forward();
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            _ => InteractionEffect::Unhandled,
        }
    }

    pub(super) fn handle_composer_editing_keystroke(
        &mut self,
        stroke: Keystroke,
    ) -> InteractionEffect {
        match stroke.code {
            KeyCodeName::Char(ch) if !stroke.modifiers.ctrl() && !stroke.modifiers.meta() => {
                self.buffer.insert_char(ch);
                self.history.on_user_edit(self.buffer.text());
                self.completions
                    .update_for_buffer(self.buffer.text(), self.buffer.cursor_byte());
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Space
                if !stroke.modifiers.ctrl()
                    && !stroke.modifiers.meta()
                    && !stroke.modifiers.alt() =>
            {
                self.buffer.insert_char(' ');
                self.history.on_user_edit(self.buffer.text());
                self.completions
                    .update_for_buffer(self.buffer.text(), self.buffer.cursor_byte());
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Backspace => {
                self.buffer.backspace();
                self.history.on_user_edit(self.buffer.text());
                self.completions
                    .update_for_buffer(self.buffer.text(), self.buffer.cursor_byte());
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Delete => {
                self.buffer.delete_forward();
                self.history.on_user_edit(self.buffer.text());
                self.completions
                    .update_for_buffer(self.buffer.text(), self.buffer.cursor_byte());
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Left => {
                self.buffer.move_left();
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Right => {
                self.buffer.move_right();
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::Home => {
                self.buffer.move_home();
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyCodeName::End => {
                self.buffer.move_end();
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            _ => InteractionEffect::Unhandled,
        }
    }
}
