#![forbid(unsafe_code)]
//! Shared composer buffer, multiline continuation detector, prompt stash stack (`Ctrl+S`/`Ctrl+U`),
//! incremental reverse history search (`Ctrl+R`), and slash/`@file` completion engine (`Track L84.J.2`).

use serde::{Deserialize, Serialize};

use crate::prompt_history::{PromptHistoryState, is_cursor_at_first_line, is_cursor_at_last_line};

/// Returns `true` if `text` requires multiline continuation on `Enter` instead of immediate submission:
/// - Ends with an unescaped trailing backslash (`\`), OR
/// - Contains an odd number of triple-backtick code fences (```` ``` ````).
#[must_use]
pub fn needs_multiline_continuation(text: &str) -> bool {
    let trimmed_end = text.trim_end_matches([' ', '\t', '\r']);
    if trimmed_end.ends_with('\\') {
        let backslashes = trimmed_end.chars().rev().take_while(|&c| c == '\\').count();
        if backslashes % 2 == 1 {
            return true;
        }
    }
    let fence_count = text.matches("```").count();
    fence_count % 2 == 1
}

/// LIFO stack of stashed prompt drafts (`Ctrl+S` push / `Ctrl+U` pop).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PromptStashStack {
    entries: Vec<(String, usize)>,
}

impl PromptStashStack {
    /// Creates an empty [`PromptStashStack`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Returns the number of stashed drafts on the stack.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no drafts are stashed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Pushes `(text, cursor_byte_offset)` onto the stash stack if `text` is non-empty.
    pub fn push(&mut self, text: String, cursor_byte_offset: usize) -> bool {
        if text.is_empty() {
            return false;
        }
        let clamped = cursor_byte_offset.min(text.len());
        self.entries.push((text, clamped));
        true
    }

    /// Pops the most recently stashed `(text, cursor_byte_offset)` from the stack.
    pub fn pop(&mut self) -> Option<(String, usize)> {
        self.entries.pop()
    }
}

/// Active state of an interactive reverse/forward history search (`Ctrl+R` / `Ctrl+S`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReverseHistorySearchState {
    /// Whether interactive history search is currently open.
    pub active: bool,
    /// Current query substring typed by the user.
    pub query: String,
    /// Matched index inside `PromptHistoryState::entries`, if any.
    pub matched_index: Option<usize>,
    /// Unsubmitted draft saved before entering `Ctrl+R` so `Esc` / `Ctrl+G` restores it verbatim.
    pub pre_search_draft: String,
    /// Cursor byte offset in `pre_search_draft`.
    pub pre_search_cursor: usize,
}

impl ReverseHistorySearchState {
    /// Starts a reverse history search, snapshotting the current draft and finding the newest match.
    pub fn begin(
        &mut self,
        current_draft: &str,
        current_cursor: usize,
        history: &PromptHistoryState,
    ) {
        self.active = true;
        self.query.clear();
        current_draft.clone_into(&mut self.pre_search_draft);
        self.pre_search_cursor = current_cursor.min(current_draft.len());
        self.matched_index = history.entries().len().checked_sub(1);
    }

    /// Appends a character to the search query and finds the latest matching entry at or before `matched_index`.
    pub fn push_query_char(&mut self, ch: char, history: &PromptHistoryState) -> Option<String> {
        self.query.push(ch);
        self.find_match_backward(history, false)
    }

    /// Removes the last character from the search query and refreshes the match.
    pub fn backspace_query(&mut self, history: &PromptHistoryState) -> Option<String> {
        self.query.pop();
        self.find_match_backward(history, false)
    }

    /// Steps to the next older entry matching `self.query` (`Ctrl+R`).
    pub fn next_older(&mut self, history: &PromptHistoryState) -> Option<String> {
        self.find_match_backward(history, true)
    }

    /// Steps to the next newer entry matching `self.query` (`Ctrl+S`).
    pub fn next_newer(&mut self, history: &PromptHistoryState) -> Option<String> {
        let entries = history.entries();
        if entries.is_empty() {
            self.matched_index = None;
            return None;
        }
        let needle = self.query.to_ascii_lowercase();
        let start = self.matched_index.map_or(0, |idx| idx.saturating_add(1));
        for (idx, item) in entries.iter().enumerate().skip(start) {
            if needle.is_empty() || item.to_ascii_lowercase().contains(&needle) {
                self.matched_index = Some(idx);
                return Some(item.clone());
            }
        }
        self.matched_index.and_then(|i| entries.get(i).cloned())
    }

    fn find_match_backward(
        &mut self,
        history: &PromptHistoryState,
        step_before_current: bool,
    ) -> Option<String> {
        let entries = history.entries();
        if entries.is_empty() {
            self.matched_index = None;
            return None;
        }
        let start_inclusive = match self.matched_index {
            Some(0) if step_before_current => return entries.first().cloned(),
            Some(idx) if step_before_current => idx - 1,
            Some(idx) => idx.min(entries.len() - 1),
            None => entries.len() - 1,
        };
        let needle = self.query.to_ascii_lowercase();
        for idx in (0..=start_inclusive).rev() {
            if let Some(entry) = entries.get(idx)
                && (needle.is_empty() || entry.to_ascii_lowercase().contains(&needle))
            {
                self.matched_index = Some(idx);
                return Some(entry.clone());
            }
        }
        self.matched_index = None;
        None
    }

    /// Returns the currently matched history text, if any.
    #[must_use]
    pub fn matched_text<'a>(&self, history: &'a PromptHistoryState) -> Option<&'a str> {
        self.matched_index
            .and_then(|idx| history.entries().get(idx))
            .map(String::as_str)
    }
}

/// Completion candidate for `/` slash commands or `@` file/workspace references.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionCandidate {
    /// Replacement text to insert (e.g. `"/rewind"` or `"@crates/flm-chat/src/lib.rs"`).
    pub replacement: String,
    /// Short summary label.
    pub description: String,
}

/// Stateful completion popup controller for `/` slash commands and `@` mentions.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CompletionEngine {
    /// Registered slash commands `(command, description)`.
    catalog: Vec<CompletionCandidate>,
    /// Active filtered candidates when the popup is visible.
    active_candidates: Vec<CompletionCandidate>,
    /// Selected index in `active_candidates`.
    selected_index: usize,
    /// Byte offset where the active `/` or `@` token begins in the composer buffer.
    token_start_byte: usize,
}

impl CompletionEngine {
    /// Creates a [`CompletionEngine`] populated with canonical `ferrisLM` slash commands.
    #[must_use]
    pub fn with_default_slash_catalog() -> Self {
        let defaults = [
            ("/help", "Show interactive commands & keybindings"),
            ("/keybindings", "Inspect or import keyboard shortcuts"),
            ("/rewind", "Open 4-way conversation & code rewind picker"),
            ("/plan", "Toggle read-only planning mode"),
            ("/goal", "Start autonomous stop-hook evaluation loop"),
            ("/advisor", "Invoke dual-model higher-tier advisor"),
            ("/batch", "Decompose task across parallel worktrees"),
            (
                "/doctor",
                "Run deep configuration & environment diagnostics",
            ),
            ("/compact", "Compress older trajectory turns"),
            ("/clear", "Clear active conversation context"),
            ("/model", "Switch active inference model"),
            ("/ps", "List active background tasks & subagents"),
            ("/stop", "Cancel background task by ID"),
        ];
        Self {
            catalog: defaults
                .into_iter()
                .map(|(replacement, description)| CompletionCandidate {
                    replacement: replacement.to_owned(),
                    description: description.to_owned(),
                })
                .collect(),
            active_candidates: Vec::new(),
            selected_index: 0,
            token_start_byte: 0,
        }
    }

    /// Registers an additional completion candidate (e.g. `@file` path or custom skill).
    pub fn register_candidate(
        &mut self,
        replacement: impl Into<String>,
        description: impl Into<String>,
    ) {
        self.catalog.push(CompletionCandidate {
            replacement: replacement.into(),
            description: description.into(),
        });
    }

    /// Returns `true` if the completion popup currently has candidates open.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        !self.active_candidates.is_empty()
    }

    /// Returns the currently active completion candidates.
    #[must_use]
    pub fn candidates(&self) -> &[CompletionCandidate] {
        &self.active_candidates
    }

    /// Returns the currently highlighted candidate index.
    #[must_use]
    pub const fn selected_index(&self) -> usize {
        self.selected_index
    }

    /// Recomputes completions for `text` at `cursor_byte`.
    pub fn update_for_buffer(&mut self, text: &str, cursor_byte: usize) {
        let clamped = text.floor_char_boundary(cursor_byte.min(text.len()));
        let prefix = &text[..clamped];
        let token_start = prefix
            .char_indices()
            .rev()
            .find(|(_, c)| c.is_whitespace())
            .map_or(0, |(idx, c)| idx + c.len_utf8());
        let token = &prefix[token_start..];
        if (token.starts_with('/') || token.starts_with('@')) && !token.contains('\n') {
            let lower = token.to_ascii_lowercase();
            self.active_candidates = self
                .catalog
                .iter()
                .filter(|c| c.replacement.to_ascii_lowercase().starts_with(&lower))
                .cloned()
                .collect();
            self.token_start_byte = token_start;
            if self.selected_index >= self.active_candidates.len() {
                self.selected_index = 0;
            }
        } else {
            self.dismiss();
        }
    }

    /// Moves selection to the next completion candidate.
    pub const fn select_next(&mut self) {
        if !self.active_candidates.is_empty() {
            self.selected_index = (self.selected_index + 1) % self.active_candidates.len();
        }
    }

    /// Moves selection to the previous completion candidate.
    pub const fn select_prev(&mut self) {
        if !self.active_candidates.is_empty() {
            self.selected_index = if self.selected_index == 0 {
                self.active_candidates.len() - 1
            } else {
                self.selected_index - 1
            };
        }
    }

    /// Accepts the currently highlighted candidate and returns its replacement + token start offset.
    pub fn accept_selected(&mut self) -> Option<(usize, CompletionCandidate)> {
        if self.active_candidates.is_empty() {
            return None;
        }
        let chosen = self.active_candidates.get(self.selected_index)?.clone();
        let start = self.token_start_byte;
        self.dismiss();
        Some((start, chosen))
    }

    /// Dismisses the completion popup.
    pub fn dismiss(&mut self) {
        self.active_candidates.clear();
        self.selected_index = 0;
    }
}

/// UTF-8 char-boundary-safe multiline prompt composer buffer shared by CLI, TUI, and Flutter.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SharedComposerBuffer {
    text: String,
    cursor_byte: usize,
}

impl SharedComposerBuffer {
    /// Creates a new empty [`SharedComposerBuffer`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            text: String::new(),
            cursor_byte: 0,
        }
    }

    /// Returns the current UTF-8 text slice.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the current cursor byte offset (always guaranteed to lie on a valid UTF-8 char boundary).
    #[must_use]
    pub const fn cursor_byte(&self) -> usize {
        self.cursor_byte
    }

    /// Returns `true` if the buffer is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Replaces the entire buffer contents and places the cursor at the end (or clamped offset).
    pub fn set_text(&mut self, new_text: impl Into<String>, cursor_byte: Option<usize>) {
        self.text = new_text.into();
        let raw = cursor_byte.unwrap_or(self.text.len()).min(self.text.len());
        self.cursor_byte = self.snap_to_char_boundary(raw);
    }

    /// Clears the buffer and resets cursor to `0`.
    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor_byte = 0;
    }

    /// Inserts a single Unicode scalar at the current cursor position.
    pub fn insert_char(&mut self, ch: char) {
        let pos = self.snap_to_char_boundary(self.cursor_byte);
        self.text.insert(pos, ch);
        self.cursor_byte = pos + ch.len_utf8();
    }

    /// Inserts a UTF-8 string (e.g. bracketed paste or completion) at the current cursor position.
    pub fn insert_str(&mut self, s: &str) {
        let pos = self.snap_to_char_boundary(self.cursor_byte);
        self.text.insert_str(pos, s);
        self.cursor_byte = pos + s.len();
    }

    /// Deletes the character immediately preceding the cursor (`Backspace`).
    pub fn backspace(&mut self) -> bool {
        let pos = self.snap_to_char_boundary(self.cursor_byte);
        if pos == 0 {
            return false;
        }
        if let Some((prev_idx, _)) = self.text[..pos].char_indices().next_back() {
            self.text.replace_range(prev_idx..pos, "");
            self.cursor_byte = prev_idx;
            true
        } else {
            false
        }
    }

    /// Deletes the character immediately under/after the cursor (`Delete`).
    pub fn delete_forward(&mut self) -> bool {
        let pos = self.snap_to_char_boundary(self.cursor_byte);
        if pos >= self.text.len() {
            return false;
        }
        if let Some(ch) = self.text[pos..].chars().next() {
            self.text.replace_range(pos..pos + ch.len_utf8(), "");
            true
        } else {
            false
        }
    }

    /// Moves the cursor one character to the left.
    pub fn move_left(&mut self) -> bool {
        let pos = self.snap_to_char_boundary(self.cursor_byte);
        if let Some((prev_idx, _)) = self.text[..pos].char_indices().next_back() {
            self.cursor_byte = prev_idx;
            true
        } else {
            false
        }
    }

    /// Moves the cursor one character to the right.
    pub fn move_right(&mut self) -> bool {
        let pos = self.snap_to_char_boundary(self.cursor_byte);
        if let Some(ch) = self.text[pos..].chars().next() {
            self.cursor_byte = pos + ch.len_utf8();
            true
        } else {
            false
        }
    }

    /// Moves the cursor to the start of the current line (`Home` / `0`).
    pub fn move_home(&mut self) {
        let pos = self.snap_to_char_boundary(self.cursor_byte);
        self.cursor_byte = self.text[..pos].rfind('\n').map_or(0, |idx| idx + 1);
    }

    /// Moves the cursor to the end of the current line (`End` / `$`).
    pub fn move_end(&mut self) {
        let pos = self.snap_to_char_boundary(self.cursor_byte);
        self.cursor_byte = self.text[pos..]
            .find('\n')
            .map_or(self.text.len(), |rel| pos + rel);
    }

    /// Returns `true` if the cursor lies on the first line of the buffer.
    #[must_use]
    pub fn is_at_first_line(&self) -> bool {
        is_cursor_at_first_line(&self.text, self.cursor_byte)
    }

    /// Returns `true` if the cursor lies on the last line of the buffer.
    #[must_use]
    pub fn is_at_last_line(&self) -> bool {
        is_cursor_at_last_line(&self.text, self.cursor_byte)
    }

    fn snap_to_char_boundary(&self, mut offset: usize) -> usize {
        offset = offset.min(self.text.len());
        while offset > 0 && !self.text.is_char_boundary(offset) {
            offset -= 1;
        }
        offset
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_engine_handles_multibyte_whitespace_and_non_char_boundary_cursors() {
        let mut engine = CompletionEngine::with_default_slash_catalog();

        // Multi-byte NBSP (\u{00A0}, 2 bytes) and Ideographic Space (\u{3000}, 3 bytes)
        let nbsp_buf = "hello\u{00A0}/re";
        engine.update_for_buffer(nbsp_buf, nbsp_buf.len());
        assert!(engine.is_open());
        let accepted = engine.accept_selected().expect("accept /rewind");
        assert_eq!(accepted.0, "hello\u{00A0}".len());
        assert_eq!(accepted.1.replacement, "/rewind");

        let ideographic_buf = "日本語\u{3000}/pl";
        // Also test cursor_byte landing mid-char inside a 3-byte char
        engine.update_for_buffer(ideographic_buf, 4);
        assert!(!engine.is_open());

        engine.update_for_buffer(ideographic_buf, ideographic_buf.len());
        assert!(engine.is_open());
        let accepted_2 = engine.accept_selected().expect("accept /plan");
        assert_eq!(accepted_2.0, "日本語\u{3000}".len());
        assert_eq!(accepted_2.1.replacement, "/plan");
    }
}
