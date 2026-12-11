//! Draft-preserving prompt history navigator shared across CLI and UI frontends.
//!
//! Guarantees that when a user types an unsubmitted draft prompt, navigates upwards (`↑`)
//! through historical prompts, and then navigates downwards (`↓`) back to the live slot,
//! the exact unsubmitted draft is restored verbatim.

use serde::{Deserialize, Serialize};

/// Determines whether a byte/character offset lies on the first line of `text`.
#[must_use]
pub fn is_cursor_at_first_line(text: &str, cursor_offset: usize) -> bool {
    let clamped = cursor_offset.min(text.len());
    !text[..clamped].contains('\n')
}

/// Determines whether a byte/character offset lies on the last line of `text`.
#[must_use]
pub fn is_cursor_at_last_line(text: &str, cursor_offset: usize) -> bool {
    let clamped = cursor_offset.min(text.len());
    !text[clamped..].contains('\n')
}

/// Draft-preserving prompt history state machine.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PromptHistoryState {
    /// Chronological list of submitted user prompts (oldest to newest).
    entries: Vec<String>,
    /// Current cursor index in `0..=entries.len`.
    /// When `cursor == entries.len`, the user is at the live draft slot.
    cursor: usize,
    /// Snapshot of the unsubmitted draft text captured before navigating up into history.
    saved_draft: String,
}

impl PromptHistoryState {
    /// Creates an empty `PromptHistoryState`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            cursor: 0,
            saved_draft: String::new(),
        }
    }

    /// Creates a `PromptHistoryState` initialized with existing historical entries.
    #[must_use]
    pub const fn with_entries(entries: Vec<String>) -> Self {
        let cursor = entries.len();
        Self {
            entries,
            cursor,
            saved_draft: String::new(),
        }
    }

    /// Returns the slice of recorded history entries.
    #[must_use]
    pub fn entries(&self) -> &[String] {
        &self.entries
    }

    /// Returns the current cursor position (`0..=entries.len`).
    #[must_use]
    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    /// Returns the currently saved draft text.
    #[must_use]
    pub fn saved_draft(&self) -> &str {
        &self.saved_draft
    }

    /// Returns `true` if the cursor is currently pointing at the live draft slot.
    #[must_use]
    pub const fn is_at_live_draft(&self) -> bool {
        self.cursor == self.entries.len()
    }

    /// Navigates upwards (older prompt) if `is_at_first_line` is true.
    ///
    /// If transitioning from the live draft slot (`cursor == entries.len`), snapshots
    /// `current_text` into `saved_draft` so a subsequent `navigate_down` restores it.
    pub fn navigate_up(&mut self, current_text: &str, is_at_first_line: bool) -> Option<String> {
        if !is_at_first_line || self.entries.is_empty() || self.cursor == 0 {
            return None;
        }

        if self.cursor == self.entries.len() {
            current_text.clone_into(&mut self.saved_draft);
        }

        self.cursor -= 1;
        self.entries.get(self.cursor).cloned()
    }

    /// Navigates downwards (newer prompt or back to live draft) if `is_at_last_line` is true.
    ///
    /// When reaching `cursor == entries.len`, restores and returns `saved_draft`.
    pub fn navigate_down(&mut self, _current_text: &str, is_at_last_line: bool) -> Option<String> {
        if !is_at_last_line || self.cursor >= self.entries.len() {
            return None;
        }

        self.cursor += 1;
        if self.cursor == self.entries.len() {
            Some(self.saved_draft.clone())
        } else {
            self.entries.get(self.cursor).cloned()
        }
    }

    /// Notifies the state machine that the user manually edited the text field.
    ///
    /// If the user was browsing history (`cursor < entries.len`), detaches from history
    /// back to the live slot and updates `saved_draft`.
    pub fn on_user_edit(&mut self, current_text: &str) {
        self.cursor = self.entries.len();
        current_text.clone_into(&mut self.saved_draft);
    }

    /// Records a submitted prompt into history, deduplicating consecutive identical entries,
    /// and resets the cursor and saved draft.
    pub fn record_submission(&mut self, submitted_prompt: &str) {
        let trimmed = submitted_prompt.trim();
        if !trimmed.is_empty() && self.entries.last().map(String::as_str) != Some(trimmed) {
            self.entries.push(trimmed.to_owned());
        }
        self.cursor = self.entries.len();
        self.saved_draft.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_draft_preserved_on_up_and_down() {
        let mut history = PromptHistoryState::with_entries(vec![
            "first prompt".to_owned(),
            "second prompt".to_owned(),
        ]);

        // User types a new draft without submitting
        let draft = "in-progress draft prompt";

        // Press Up once -> should get "second prompt" and save draft
        let up1 = history.navigate_up(draft, true);
        assert_eq!(up1.as_deref(), Some("second prompt"));
        assert_eq!(history.saved_draft(), draft);

        // Press Up again -> should get "first prompt"
        let up2 = history.navigate_up("second prompt", true);
        assert_eq!(up2.as_deref(), Some("first prompt"));

        // Press Up at top -> None
        assert_eq!(history.navigate_up("first prompt", true), None);

        // Press Down once -> "second prompt"
        let down1 = history.navigate_down("first prompt", true);
        assert_eq!(down1.as_deref(), Some("second prompt"));

        // Press Down again -> MUST restore exact draft!
        let down2 = history.navigate_down("second prompt", true);
        assert_eq!(down2.as_deref(), Some(draft));
        assert!(history.is_at_live_draft());

        // Press Down at bottom -> None
        assert_eq!(history.navigate_down(draft, true), None);
    }

    #[test]
    fn test_multiline_line_boundary_guards() {
        let mut history = PromptHistoryState::with_entries(vec!["prev".to_owned()]);
        let multiline = "line 1\nline 2";

        // Cursor on line 2 (not first line) -> navigate_up returns None
        assert!(!is_cursor_at_first_line(multiline, 8));
        assert_eq!(history.navigate_up(multiline, false), None);

        // Cursor on line 1 (first line) -> navigate_up succeeds
        assert!(is_cursor_at_first_line(multiline, 3));
        assert_eq!(
            history.navigate_up(multiline, true).as_deref(),
            Some("prev")
        );

        // Cursor on line 1 (not last line) -> navigate_down returns None
        assert!(!is_cursor_at_last_line(multiline, 3));
        assert_eq!(history.navigate_down("prev", false), None);

        // Cursor on line 2 (last line) -> navigate_down restores multiline draft
        assert!(is_cursor_at_last_line(multiline, 8));
        assert_eq!(
            history.navigate_down("prev", true).as_deref(),
            Some(multiline)
        );
    }
}
