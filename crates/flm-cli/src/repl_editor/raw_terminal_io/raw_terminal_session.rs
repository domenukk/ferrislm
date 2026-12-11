//! Interactive REPL session management, popup state, paste blocks, and event loop (`L149.B.1`).

#![forbid(unsafe_code)]

use std::{
    io,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

use flm_chat::interaction::{
    InteractionEffect, InteractionEngine, MonotonicClock, SharedComposerBuffer,
};
use flm_config::{
    ChordBindingSpec, KeyAction, KeyCodeName, KeyHostPlatform, KeybindingConfig, Keystroke,
};

use super::{
    ExternalEditorRunner, PASTE_COLLAPSE_LINE_THRESHOLD, RawModeSessionGuard, TerminalInputEvent,
    TerminalIo,
};

/// Collapsed multi-line bracketed paste block with placeholder reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollapsedPasteBlock {
    /// Incremental paste counter ID.
    pub id: usize,
    /// Number of lines contained in the pasted block.
    pub line_count: usize,
    /// Synthetic placeholder text inserted into the composer draft.
    pub placeholder: String,
    /// Raw un-collapsed multiline content.
    pub raw_content: String,
}

/// Category of interactive popup triggered within the terminal prompt session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComposerPopupKind {
    /// Slash command trigger (`/`).
    SlashCommand,
    /// Context reference trigger (`@`).
    AtMention,
    /// Universal command palette (`Ctrl+P` / `Ctrl+K`).
    CommandPalette,
}

/// Candidate item displayed within an active terminal popup menu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopupCandidateItem {
    /// Popup category.
    pub kind: ComposerPopupKind,
    /// Inserted text value.
    pub value: String,
    /// Human-readable explanation.
    pub description: String,
}

/// Active popup state machine tracking filtered candidates and cursor selection.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LivePopupState {
    /// Currently active popup category, if any.
    pub active_kind: Option<ComposerPopupKind>,
    /// Search query string typed after the trigger character.
    pub query: String,
    token_start_byte: usize,
    /// Filtered list of matching candidate items.
    pub filtered_items: Vec<PopupCandidateItem>,
    /// Currently highlighted item index.
    pub selected_index: usize,
}

impl LivePopupState {
    const fn is_open(&self) -> bool {
        self.active_kind.is_some() && !self.filtered_items.is_empty()
    }

    const fn select_next(&mut self) {
        if !self.filtered_items.is_empty() {
            self.selected_index = (self.selected_index + 1) % self.filtered_items.len();
        }
    }

    const fn select_prev(&mut self) {
        if !self.filtered_items.is_empty() {
            self.selected_index = if self.selected_index == 0 {
                self.filtered_items.len() - 1
            } else {
                self.selected_index - 1
            };
        }
    }

    fn selected_item(&self) -> Option<&PopupCandidateItem> {
        self.filtered_items.get(self.selected_index)
    }

    fn dismiss(&mut self) {
        self.active_kind = None;
        self.query.clear();
        self.token_start_byte = 0;
        self.filtered_items.clear();
        self.selected_index = 0;
    }
}

fn cursor_row_col(text: &str, cursor_byte: usize) -> (usize, usize) {
    let clamped = text.floor_char_boundary(cursor_byte.min(text.len()));
    let prefix = &text[..clamped];
    let row = prefix.matches('\n').count();
    let line_start = prefix.rfind('\n').map_or(0, |idx| idx + 1);
    (row, prefix[line_start..].chars().count())
}

fn move_cursor_vertical(buffer: &mut SharedComposerBuffer, delta_rows: isize) -> bool {
    let text = buffer.text();
    let lines: Vec<&str> = text.split('\n').collect();
    if lines.len() <= 1 {
        return false;
    }
    let (row, col_chars) = cursor_row_col(text, buffer.cursor_byte());
    let Some(target_row) = row.checked_add_signed(delta_rows) else {
        return false;
    };
    let Some(&target_line) = lines.get(target_row) else {
        return false;
    };
    let byte_offset: usize = lines.iter().take(target_row).map(|l| l.len() + 1).sum();
    let clamped_col_bytes: usize = target_line
        .chars()
        .take(col_chars)
        .map(char::len_utf8)
        .sum();
    let owned = text.to_owned();
    buffer.set_text(owned, Some(byte_offset + clamped_col_bytes));
    true
}

/// Interactive terminal prompt session orchestrating keystrokes, popups, and raw-mode redraws.
#[derive(Debug)]
pub struct InteractiveCliPromptSession {
    /// Underlying keystroke interaction engine.
    pub engine: InteractionEngine,
    editor_runner: ExternalEditorRunner,
    pasted_blocks: Vec<CollapsedPasteBlock>,
    paste_counter: usize,
    popup_catalog: Vec<PopupCandidateItem>,
    /// Live popup state tracking open suggestions.
    pub popup: LivePopupState,
    last_accepted_popup_item: Option<String>,
    inline_shell_mode: bool,
    last_shell_command: Option<String>,
    dispatched_actions: Vec<(KeyAction, u64)>,
    exit_requested: bool,
}

impl InteractiveCliPromptSession {
    /// Construct a new interactive prompt session with default popups and chords.
    pub fn new(
        mut config: KeybindingConfig,
        clock: Arc<dyn MonotonicClock>,
        editor_runner: ExternalEditorRunner,
    ) -> Self {
        let external_keys = vec![
            "ctrl+g".to_owned(),
            "ctrl+x ctrl+e".to_owned(),
            "ctrl+x e".to_owned(),
        ];
        config
            .chat
            .entry("chat_external_editor".to_owned())
            .or_insert(ChordBindingSpec::Multiple(external_keys));
        let palette_keys = vec!["ctrl+k".to_owned(), "ctrl+p".to_owned()];
        config
            .global
            .entry("app_command_palette".to_owned())
            .or_insert(ChordBindingSpec::Multiple(palette_keys));
        let exit_keys = vec!["ctrl+d".to_owned(), "ctrl+q".to_owned()];
        config
            .global
            .entry("app_exit".to_owned())
            .and_modify(|spec| {
                if *spec == ChordBindingSpec::Single("ctrl+d".to_owned()) {
                    *spec = ChordBindingSpec::Multiple(exit_keys.clone());
                }
            })
            .or_insert(ChordBindingSpec::Multiple(exit_keys));
        let mut session = Self {
            engine: InteractionEngine::new(config, KeyHostPlatform::TerminalCli, clock),
            editor_runner,
            pasted_blocks: Vec::new(),
            paste_counter: 0,
            popup_catalog: default_popup_catalog(),
            popup: LivePopupState::default(),
            last_accepted_popup_item: None,
            inline_shell_mode: false,
            last_shell_command: None,
            dispatched_actions: Vec::new(),
            exit_requested: false,
        };
        session.sync_engine_completions();
        session
    }

    fn render_frame<T: TerminalIo>(
        &self,
        terminal: &mut T,
        banner: Option<&str>,
    ) -> io::Result<()> {
        let (text, cur) = (self.engine.buffer.text(), self.engine.buffer.cursor_byte());
        terminal.render_composer_frame(text, cur, banner)
    }

    fn sync_engine_completions(&mut self) {
        for item in &self.popup_catalog {
            if matches!(
                item.kind,
                ComposerPopupKind::SlashCommand | ComposerPopupKind::AtMention
            ) {
                self.engine
                    .completions
                    .register_candidate(item.value.clone(), item.description.clone());
            }
        }
    }

    /// Returns the list of collapsed paste blocks currently tracked by this session.
    #[must_use]
    pub fn pasted_blocks(&self) -> &[CollapsedPasteBlock] {
        &self.pasted_blocks
    }

    /// Replaces all collapsed paste block placeholders in `text` with their raw contents.
    #[must_use]
    pub fn expand_pasted_placeholders(&self, text: &str) -> String {
        let mut expanded = text.to_owned();
        for block in &self.pasted_blocks {
            expanded = expanded.replace(&block.placeholder, &block.raw_content);
        }
        expanded
    }

    /// Returns the 2D `(row, col)` position of the composer buffer caret.
    #[must_use]
    pub fn cursor_2d_position(&self) -> (usize, usize) {
        cursor_row_col(self.engine.buffer.text(), self.engine.buffer.cursor_byte())
    }

    /// Returns `true` if inline shell mode (`!command`) is currently active.
    #[must_use]
    pub const fn is_inline_shell_mode(&self) -> bool {
        self.inline_shell_mode
    }

    /// Returns the last executed inline shell command, if any.
    #[must_use]
    pub fn last_shell_command(&self) -> Option<&str> {
        self.last_shell_command.as_deref()
    }

    /// Returns the last accepted popup item text, if any.
    #[must_use]
    pub fn last_accepted_popup_item(&self) -> Option<&str> {
        self.last_accepted_popup_item.as_deref()
    }

    /// Returns the history of dispatched host UI actions and timestamps.
    #[must_use]
    pub fn dispatched_actions(&self) -> &[(KeyAction, u64)] {
        &self.dispatched_actions
    }

    /// Returns `true` if `InteractionEffect::ExitApplication` was triggered during the session (`CLI-2`).
    #[must_use]
    pub const fn is_exit_requested(&self) -> bool {
        self.exit_requested
    }

    /// Process a single terminal input event, returning `Ok(Some(prompt))` on submission.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if rendering frames or running an external editor fails.
    pub fn process_event<T: TerminalIo>(
        &mut self,
        terminal: &mut T,
        event: TerminalInputEvent,
    ) -> io::Result<Option<String>> {
        match event {
            TerminalInputEvent::Eof => {
                if self.engine.buffer.is_empty() {
                    Ok(None)
                } else {
                    let trimmed = self.engine.buffer.text().trim().to_owned();
                    let text = self.finalize_submission(&trimmed);
                    self.engine.buffer.clear();
                    Ok(Some(text))
                }
            }
            TerminalInputEvent::AdvanceClockMs(_) => Ok(None),
            TerminalInputEvent::BracketedPaste(pasted) => {
                let line_count = pasted.split('\n').count();
                let banner = if line_count >= PASTE_COLLAPSE_LINE_THRESHOLD {
                    self.paste_counter += 1;
                    let placeholder =
                        format!("[Pasted {line_count} lines #{}]", self.paste_counter);
                    self.pasted_blocks.push(CollapsedPasteBlock {
                        id: self.paste_counter,
                        line_count,
                        placeholder: placeholder.clone(),
                        raw_content: pasted,
                    });
                    self.engine.buffer.insert_str(&placeholder);
                    Some(format!("paste_collapsed:{}", self.paste_counter))
                } else {
                    self.engine.buffer.insert_str(&pasted);
                    None
                };
                self.recompute_inline_popup();
                self.render_frame(terminal, banner.as_deref())?;
                Ok(None)
            }
            TerminalInputEvent::Key(stroke) => self.handle_key_event(terminal, stroke),
        }
    }

    fn handle_key_event<T: TerminalIo>(
        &mut self,
        terminal: &mut T,
        stroke: Keystroke,
    ) -> io::Result<Option<String>> {
        if stroke.code == KeyCodeName::Char('p')
            && stroke.modifiers.ctrl()
            && !stroke.modifiers.alt()
            && !stroke.modifiers.meta()
        {
            self.open_command_palette();
            self.render_frame(terminal, Some("popup:command_palette"))?;
            return Ok(None);
        }
        if (self.popup.is_open()
            || self.popup.active_kind == Some(ComposerPopupKind::CommandPalette))
            && self.handle_popup_keystroke(terminal, &stroke)?
        {
            return Ok(None);
        }
        if stroke.code == KeyCodeName::Char('!')
            && !stroke.modifiers.ctrl()
            && !stroke.modifiers.alt()
            && !stroke.modifiers.meta()
            && self.engine.buffer.is_empty()
        {
            self.inline_shell_mode = !self.inline_shell_mode;
            let banner = if self.inline_shell_mode {
                "mode:shell"
            } else {
                "mode:chat"
            };
            self.render_frame(terminal, Some(banner))?;
            return Ok(None);
        }
        if self.inline_shell_mode
            && self.engine.buffer.is_empty()
            && matches!(stroke.code, KeyCodeName::Backspace | KeyCodeName::Escape)
        {
            self.inline_shell_mode = false;
            self.render_frame(terminal, Some("mode:chat"))?;
            return Ok(None);
        }
        if !stroke.modifiers.ctrl()
            && !stroke.modifiers.alt()
            && !stroke.modifiers.shift()
            && !stroke.modifiers.meta()
        {
            let delta = match stroke.code {
                KeyCodeName::Up => -1,
                KeyCodeName::Down => 1,
                _ => 0,
            };
            if delta != 0 && move_cursor_vertical(&mut self.engine.buffer, delta) {
                let (row, col) = self.cursor_2d_position();
                self.render_frame(terminal, Some(&format!("cursor:{row},{col}")))?;
                return Ok(None);
            }
        }
        let effect = self.engine.handle_keystroke(stroke);
        self.recompute_inline_popup();
        self.apply_interaction_effect(terminal, effect)
    }

    fn apply_interaction_effect<T: TerminalIo>(
        &mut self,
        terminal: &mut T,
        effect: InteractionEffect,
    ) -> io::Result<Option<String>> {
        match effect {
            InteractionEffect::SubmitPrompt { prompt } => {
                self.popup.dismiss();
                Ok(Some(self.finalize_submission(&prompt)))
            }
            InteractionEffect::ExitApplication => {
                self.exit_requested = true;
                Ok(None)
            }
            InteractionEffect::OpenExternalEditor { draft, .. } => {
                let expanded_draft = self.expand_pasted_placeholders(&draft);
                let updated = self.editor_runner.edit_draft(terminal, &expanded_draft)?;
                let trimmed = updated.trim_end_matches(['\r', '\n']).to_owned();
                self.engine.buffer.set_text(trimmed, None);
                self.recompute_inline_popup();
                self.render_frame(terminal, Some("external_editor_restored"))?;
                Ok(None)
            }
            InteractionEffect::ChordPending { prefix } => {
                self.render_frame(terminal, Some(&format!("chord:{prefix}")))?;
                Ok(None)
            }
            InteractionEffect::TaintSafetyLocked { reason, .. } => {
                self.render_frame(terminal, Some(&reason))?;
                Ok(None)
            }
            InteractionEffect::HostUiAction { action } => {
                self.dispatched_actions.push((action, 0));
                if action == KeyAction::AppCommandPalette {
                    self.open_command_palette();
                    self.render_frame(terminal, Some("popup:command_palette"))?;
                }
                Ok(None)
            }
            _ => {
                let status = if self.popup.is_open() {
                    Some("popup:open")
                } else if self.inline_shell_mode {
                    Some("mode:shell")
                } else {
                    None
                };
                self.render_frame(terminal, status)?;
                Ok(None)
            }
        }
    }

    fn finalize_submission(&mut self, prompt: &str) -> String {
        let expanded = self.expand_pasted_placeholders(prompt);
        if self.inline_shell_mode {
            self.inline_shell_mode = false;
            let trimmed = expanded.trim_start_matches('!').trim().to_owned();
            self.last_shell_command = Some(trimmed.clone());
            if expanded.starts_with('!') {
                expanded
            } else {
                format!("!{trimmed}")
            }
        } else if let Some(stripped) = expanded.strip_prefix('!') {
            self.last_shell_command = Some(stripped.trim().to_owned());
            expanded
        } else {
            expanded
        }
    }

    fn open_command_palette(&mut self) {
        self.popup.active_kind = Some(ComposerPopupKind::CommandPalette);
        self.popup.query.clear();
        self.popup.token_start_byte = self.engine.buffer.cursor_byte();
        self.popup.selected_index = 0;
        self.filter_command_palette();
    }

    fn filter_command_palette(&mut self) {
        let q = self.popup.query.to_ascii_lowercase();
        self.popup.filtered_items = self
            .popup_catalog
            .iter()
            .filter(|c| c.kind == ComposerPopupKind::CommandPalette)
            .filter(|c| {
                q.is_empty()
                    || fuzzy_subsequence_match(&c.value.to_ascii_lowercase(), &q)
                    || fuzzy_subsequence_match(&c.description.to_ascii_lowercase(), &q)
            })
            .cloned()
            .collect();
        if self.popup.selected_index >= self.popup.filtered_items.len() {
            self.popup.selected_index = 0;
        }
    }

    fn recompute_inline_popup(&mut self) {
        if self.popup.active_kind == Some(ComposerPopupKind::CommandPalette) {
            return;
        }
        let text = self.engine.buffer.text();
        let cursor = text.floor_char_boundary(self.engine.buffer.cursor_byte().min(text.len()));
        let prefix = &text[..cursor];
        let token_start = prefix
            .char_indices()
            .rev()
            .find(|(_, c)| c.is_whitespace())
            .map_or(0, |(idx, c)| idx + c.len_utf8());
        let token = &prefix[token_start..];
        let matched_kind = if let Some(q) = token.strip_prefix('/') {
            (!q.contains('\n')).then_some((ComposerPopupKind::SlashCommand, q, '/'))
        } else if let Some(q) = token.strip_prefix('@') {
            (!q.contains('\n')).then_some((ComposerPopupKind::AtMention, q, '@'))
        } else {
            None
        };
        if let Some((kind, query, sigil)) = matched_kind {
            let q = query.to_ascii_lowercase();
            self.popup.active_kind = Some(kind);
            self.popup.query = query.to_owned();
            self.popup.token_start_byte = token_start;
            self.popup.filtered_items = self
                .popup_catalog
                .iter()
                .filter(|c| c.kind == kind)
                .filter(|c| {
                    let body = c.value.trim_start_matches(sigil).to_ascii_lowercase();
                    q.is_empty() || fuzzy_subsequence_match(&body, &q)
                })
                .cloned()
                .collect();
            if self.popup.selected_index >= self.popup.filtered_items.len() {
                self.popup.selected_index = 0;
            }
        } else {
            self.popup.dismiss();
        }
    }

    fn handle_popup_keystroke<T: TerminalIo>(
        &mut self,
        terminal: &mut T,
        stroke: &Keystroke,
    ) -> io::Result<bool> {
        match stroke.code {
            KeyCodeName::Up => {
                self.popup.select_prev();
                let banner = format!("popup_idx:{}", self.popup.selected_index);
                self.render_frame(terminal, Some(&banner))?;
                Ok(true)
            }
            KeyCodeName::Down => {
                self.popup.select_next();
                let banner = format!("popup_idx:{}", self.popup.selected_index);
                self.render_frame(terminal, Some(&banner))?;
                Ok(true)
            }
            KeyCodeName::Escape => {
                self.popup.dismiss();
                self.engine.completions.dismiss();
                self.render_frame(terminal, Some("popup:dismissed"))?;
                Ok(true)
            }
            KeyCodeName::Tab | KeyCodeName::Enter
                if !stroke.modifiers.shift()
                    && !stroke.modifiers.ctrl()
                    && !stroke.modifiers.alt() =>
            {
                if let Some(chosen) = self.popup.selected_item().cloned() {
                    self.last_accepted_popup_item = Some(chosen.value.clone());
                    if matches!(
                        chosen.kind,
                        ComposerPopupKind::SlashCommand | ComposerPopupKind::AtMention
                    ) {
                        let current = self.engine.buffer.text().to_owned();
                        let cursor = current.floor_char_boundary(
                            self.engine.buffer.cursor_byte().min(current.len()),
                        );
                        let start =
                            current.floor_char_boundary(self.popup.token_start_byte.min(cursor));
                        let updated = format!(
                            "{}{} {}",
                            &current[..start],
                            chosen.value,
                            &current[cursor..]
                        );
                        let new_cursor = start + chosen.value.len() + 1;
                        self.engine.buffer.set_text(updated, Some(new_cursor));
                        self.popup.dismiss();
                        self.engine.completions.dismiss();
                        let banner = format!("popup_accepted:{}", chosen.value);
                        self.render_frame(terminal, Some(&banner))?;
                        return Ok(true);
                    }
                    self.popup.dismiss();
                    let banner = format!("palette_accepted:{}", chosen.value);
                    self.render_frame(terminal, Some(&banner))?;
                    return Ok(true);
                }
                self.popup.dismiss();
                Ok(true)
            }
            KeyCodeName::Backspace
                if self.popup.active_kind == Some(ComposerPopupKind::CommandPalette) =>
            {
                self.popup.query.pop();
                self.filter_command_palette();
                self.render_frame(terminal, Some("palette_query"))?;
                Ok(true)
            }
            KeyCodeName::Char(ch)
                if self.popup.active_kind == Some(ComposerPopupKind::CommandPalette)
                    && !stroke.modifiers.ctrl()
                    && !stroke.modifiers.alt()
                    && !stroke.modifiers.meta() =>
            {
                self.popup.query.push(ch);
                self.filter_command_palette();
                self.render_frame(terminal, Some("palette_query"))?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Run an interactive prompt loop in raw terminal mode until a prompt is submitted or EOF.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if entering/leaving raw mode or reading/writing terminal events fails.
    pub fn read_prompt<T: TerminalIo>(&mut self, terminal: &mut T) -> io::Result<Option<String>> {
        let active_flag = Arc::new(AtomicBool::new(false));
        let guard = RawModeSessionGuard::enter(terminal, active_flag)?;
        let outcome = self.event_loop(terminal);
        guard.leave(terminal)?;
        outcome
    }

    fn event_loop<T: TerminalIo>(&mut self, terminal: &mut T) -> io::Result<Option<String>> {
        self.exit_requested = false;
        self.pasted_blocks.clear();
        self.paste_counter = 0;
        loop {
            let event = terminal.next_event()?;
            let is_eof = event == TerminalInputEvent::Eof;
            if let Some(submitted) = self.process_event(terminal, event)? {
                return Ok(Some(submitted));
            }
            if is_eof || self.exit_requested {
                return Ok(None);
            }
        }
    }
}

fn fuzzy_subsequence_match(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.contains(needle) {
        return true;
    }
    let mut needle_chars = needle.chars();
    let Some(mut target) = needle_chars.next() else {
        return true;
    };
    for ch in haystack.chars() {
        if ch == target {
            match needle_chars.next() {
                Some(next_target) => target = next_target,
                None => return true,
            }
        }
    }
    false
}

fn default_popup_catalog() -> Vec<PopupCandidateItem> {
    use ComposerPopupKind::{AtMention, CommandPalette, SlashCommand};
    [
        (SlashCommand, "/help", "Show interactive keyboard shortcuts"),
        (SlashCommand, "/compact", "Compact history"),
        (SlashCommand, "/review", "Review active workspace git diff"),
        (SlashCommand, "/undo", "Undo last turn and restore snapshot"),
        (SlashCommand, "/timeline", "Open timeline"),
        (AtMention, "@Cargo.toml", "Workspace root manifest"),
        (
            AtMention,
            "@crates/flm-cli/src/raw_terminal_io.rs",
            "Raw terminal I/O",
        ),
        (AtMention, "@agent:explorer", "Explorer subagent"),
        (AtMention, "@symbol:Session", "Prompt session"),
        (CommandPalette, "session:compact", "Compact Context Window"),
        (CommandPalette, "session:timeline", "Open Session Timeline"),
        (CommandPalette, "editor:external", "Open External $EDITOR"),
        (CommandPalette, "mode:cycle", "Cycle Execution Mode"),
    ]
    .into_iter()
    .map(|(kind, value, description)| PopupCandidateItem {
        kind,
        value: value.to_owned(),
        description: description.to_owned(),
    })
    .collect()
}

/// Returns `true` if `path` has a `.md` Markdown extension for external editor temporary files.
#[must_use]
pub fn is_markdown_editor_temp_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some("md")
}

#[cfg(test)]
mod tests {
    use flm_chat::interaction::SimulatedClock;

    use super::*;

    #[test]
    fn recompute_inline_popup_handles_multibyte_whitespace() {
        let clock = Arc::new(SimulatedClock::new(0));
        let mut session = InteractiveCliPromptSession::new(
            KeybindingConfig::default(),
            clock,
            ExternalEditorRunner::new(),
        );
        for ws in ['\u{00A0}', '\u{3000}'] {
            let input = format!("hello{ws}/he");
            let len = input.len();
            session.engine.buffer.set_text(input, Some(len));
            session.recompute_inline_popup();
            assert_eq!(
                session.popup.active_kind,
                Some(ComposerPopupKind::SlashCommand)
            );
            assert_eq!(session.popup.query, "he");
            assert!(
                session
                    .popup
                    .filtered_items
                    .iter()
                    .any(|item| item.value == "/help")
            );
        }
    }
}
