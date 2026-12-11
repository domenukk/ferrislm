//! Interactive REPL line editor with history persistence, continuation, and tab completion.

use std::{
    fs::{self, OpenOptions},
    io::{self, BufRead, Write},
    path::PathBuf,
};

use flm_chat::prompt_history::PromptHistoryState;

pub mod raw_terminal_io;
pub use raw_terminal_io::{
    ComposerPopupKind, CrosstermTerminalIo, DEC_SYNC_OUTPUT_BEGIN, DEC_SYNC_OUTPUT_END,
    ExternalEditorRunner, InteractiveCliPromptSession, RawModeSessionGuard,
    ScriptedMemoryTerminalIo, TerminalInputEvent, TerminalIo, format_composer_frame_redraw,
    format_synchronized_redraw, is_markdown_editor_temp_path,
};

const TRIPLE_QUOTE_DELIMITER: &str = "\"\"\"";

const BUILTIN_SKILLS: &[&str] = &[
    flm_agent::skills::BUILTIN_SKILL_CODE_REVIEW,
    flm_agent::skills::BUILTIN_SKILL_SECURITY_AUDIT,
    flm_agent::skills::BUILTIN_SKILL_REFACTOR_SIMPLIFY,
    flm_agent::skills::BUILTIN_SKILL_TEST_GENERATION,
    flm_agent::skills::BUILTIN_SKILL_DEBUG_ROOT_CAUSE,
];

/// A simple REPL editor managing draft-preserving history, continuation, and completions.
#[derive(Debug)]
pub struct ReplEditor {
    ephemeral: bool,
    history_file: PathBuf,
    prompt_history: PromptHistoryState,
    current_draft: String,
    skills: Vec<String>,
}

impl ReplEditor {
    /// Creates a new `ReplEditor`.
    #[must_use]
    pub fn new(ephemeral: bool, history_file: PathBuf) -> Self {
        let mut ed = Self {
            ephemeral,
            history_file,
            prompt_history: PromptHistoryState::new(),
            current_draft: String::new(),
            skills: Vec::new(),
        };
        ed.load_history();
        ed
    }

    /// Sets registered skill command names for tab completion (`L105.A.1`).
    pub fn set_skills<I, S>(&mut self, skills: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.skills = skills.into_iter().map(Into::into).collect();
    }

    /// Builder method attaching registered skills for tab completion (`L105.A.1`).
    #[must_use]
    pub fn with_skills<I, S>(mut self, skills: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.set_skills(skills);
        self
    }

    fn load_history(&mut self) {
        if self.ephemeral {
            return;
        }
        match fs::read_to_string(&self.history_file) {
            Ok(content) => {
                for line in content.lines() {
                    if !line.trim().is_empty() {
                        self.prompt_history.record_submission(line);
                    }
                }
            }
            Err(e) => {
                tracing::debug!("Failed to load history: {e}");
            }
        }
    }

    /// Updates the currently typed draft in the REPL buffer prior to history navigation.
    pub fn set_current_draft(&mut self, draft: impl Into<String>) {
        self.current_draft = draft.into();
    }

    /// Records a submitted prompt into history and clears the active draft buffer.
    pub fn record_submission(&mut self, submitted_prompt: &str) {
        self.prompt_history.record_submission(submitted_prompt);
        self.current_draft.clear();
    }

    fn persist_submission_to_disk(&self, trimmed: &str) {
        if self.ephemeral {
            return;
        }
        if let Some(parent) = self.history_file.parent()
            && let Err(e) = fs::create_dir_all(parent)
        {
            tracing::warn!("Failed to create history directory: {e}");
        }
        match OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.history_file)
        {
            Ok(mut file) => {
                if let Err(e) = writeln!(file, "{trimmed}") {
                    tracing::warn!("Failed to write history entry: {e}");
                }
            }
            Err(e) => {
                tracing::warn!("Failed to open history file: {e}");
            }
        }
    }

    /// Traverse history upwards (older), preserving any unsubmitted draft when leaving the bottom.
    pub fn get_history_prev(&mut self, current_text: &str) -> Option<String> {
        current_text.clone_into(&mut self.current_draft);
        self.prompt_history.navigate_up(current_text, true)
    }

    /// Traverse history downwards (newer), restoring the saved draft when returning to the bottom.
    pub fn get_history_next(&mut self, current_text: &str) -> Option<String> {
        current_text.clone_into(&mut self.current_draft);
        self.prompt_history.navigate_down(current_text, true)
    }

    /// Alias for [`Self::get_history_prev`].
    pub fn navigate_prev(&mut self, current_text: &str) -> Option<String> {
        self.get_history_prev(current_text)
    }

    /// Alias for [`Self::get_history_next`].
    pub fn navigate_next(&mut self, current_text: &str) -> Option<String> {
        self.get_history_next(current_text)
    }

    /// Search history backwards.
    #[must_use]
    pub fn search_history(&self, query: &str) -> Option<String> {
        self.prompt_history
            .entries()
            .iter()
            .rev()
            .find(|s| s.contains(query))
            .cloned()
    }

    /// Auto-completes the current line with commands, subcommands, or active IDs.
    #[must_use]
    pub fn complete_input(&self, line: &str, active_ids: &[&str]) -> Vec<String> {
        let mut matches = Vec::new();

        if let Some(prefix) = line.strip_prefix("/attach ") {
            for id in active_ids {
                if id.starts_with(prefix) {
                    matches.push(format!("/attach {id}"));
                }
            }
        } else if let Some(prefix) = line.strip_prefix("/think ") {
            for &s in flm_agent::commands::ALL_THINKING_SUBCOMMANDS {
                if s.starts_with(prefix) {
                    matches.push(format!("/think {s}"));
                }
            }
        } else if let Some(prefix) = line.strip_prefix("/agent ") {
            let sub = ["on", "off"];
            for s in sub {
                if s.starts_with(prefix) {
                    matches.push(format!("/agent {s}"));
                }
            }
        } else if let Some(prefix) = line.strip_prefix("/compact ") {
            for &s in flm_agent::context::budget::ALL_COMPACTION_SUBCOMMANDS {
                if s.starts_with(prefix) {
                    matches.push(format!("/compact {s}"));
                }
            }
        } else if !line.contains(' ') {
            for &cmd in flm_agent::commands::ALL_SLASH_COMMAND_NAMES {
                if cmd.starts_with(line) {
                    matches.push(cmd.to_owned());
                }
            }
            for &skill in BUILTIN_SKILLS {
                let cmd = format!("/{skill}");
                if cmd.starts_with(line) {
                    matches.push(cmd);
                }
            }
            for skill in &self.skills {
                let cmd = if skill.starts_with('/') {
                    skill.clone()
                } else {
                    format!("/{skill}")
                };
                if cmd.starts_with(line) {
                    matches.push(cmd);
                }
            }
        }

        if !line.starts_with('/') {
            let engine_kind = if line.starts_with('%')
                || line.starts_with("llm.")
                || line.starts_with("tools.")
                || line.starts_with("agent.")
                || line.starts_with("agents.")
                || line.ends_with('?')
            {
                flm_common::terminal::TerminalEngineKind::MontyRepl
            } else {
                flm_common::terminal::TerminalEngineKind::FlmBox
            };
            let comp = flm_agent::terminal::complete_terminal_input(
                engine_kind,
                line,
                line.len(),
                None,
                None,
                &std::collections::BTreeMap::new(),
            );
            let prefix = line.get(..comp.replace_start).unwrap_or("");
            for cand in comp.candidates {
                matches.push(format!("{prefix}{}", cand.insert_text));
            }
        }

        matches.sort();
        matches.dedup();
        matches
    }

    /// Internal reader logic for testing.
    ///
    /// # Errors
    /// Returns an error if reading from the reader fails.
    pub fn read_from<R: BufRead>(
        &mut self,
        reader: &mut R,
        prompt: &str,
    ) -> io::Result<Option<String>> {
        let mut submission = String::new();
        let mut in_triple_quote = false;

        loop {
            let p = if submission.is_empty() && !in_triple_quote {
                prompt
            } else {
                "... "
            };
            crate::out_print!("{p}");
            if let Err(e) = io::stdout().flush() {
                tracing::trace!("failed flushing stdout: {e}");
            }

            let mut line = String::new();
            let bytes_read = reader.read_line(&mut line)?; // spawn_blocking repl fallback reader

            if bytes_read == 0 {
                if submission.is_empty() && !in_triple_quote {
                    return Ok(None);
                }
                break;
            }

            if !in_triple_quote && submission.is_empty() {
                let trimmed_start = line.trim_start();
                if let Some(after_open) = trimmed_start.strip_prefix(TRIPLE_QUOTE_DELIMITER) {
                    let after_trimmed_end = after_open.trim_end_matches(['\r', '\n']);
                    if let Some(inner) = after_trimmed_end.strip_suffix(TRIPLE_QUOTE_DELIMITER) {
                        submission.push_str(inner);
                        break;
                    }
                    in_triple_quote = true;
                    submission.push_str(after_open.trim_start_matches(['\r', '\n']));
                    continue;
                }
            } else if in_triple_quote {
                let trimmed_end = line.trim_end_matches(['\r', '\n']);
                if let Some(before_close) = trimmed_end.strip_suffix(TRIPLE_QUOTE_DELIMITER) {
                    submission.push_str(before_close);
                    break;
                }
                submission.push_str(&line);
                continue;
            }

            if line.ends_with("\\\n") {
                submission.push_str(&line[..line.len() - 2]);
                submission.push('\n');
            } else if line.ends_with("\\\r\n") {
                submission.push_str(&line[..line.len() - 3]);
                submission.push('\n');
            } else {
                submission.push_str(&line);
                break;
            }
        }

        let result = submission.trim_end().to_owned();

        let trimmed = result.trim();
        if !trimmed.is_empty() {
            self.record_submission(trimmed);
            self.persist_submission_to_disk(trimmed);
        }

        if result.is_empty() && submission.is_empty() {
            Ok(None)
        } else {
            Ok(Some(result))
        }
    }

    /// Runs an interactive raw-mode prompt session over any [`TerminalIo`] backend (`L133.B.1`).
    ///
    /// # Errors
    /// Returns an error if reading or writing raw terminal events fails.
    pub fn read_interactive_session<T: TerminalIo>(
        &mut self,
        terminal: &mut T,
    ) -> io::Result<Option<String>> {
        let clock = std::sync::Arc::new(flm_chat::interaction::SystemMonotonicClock::new());
        let mut session = InteractiveCliPromptSession::new(
            flm_config::KeybindingConfig::default(),
            clock,
            ExternalEditorRunner::new(),
        );
        for entry in self.prompt_history.entries() {
            session.engine.history.record_submission(entry);
        }
        if let Some(result) = session.read_prompt(terminal)? {
            let trimmed = result.trim();
            if !trimmed.is_empty() {
                self.record_submission(trimmed);
                self.persist_submission_to_disk(trimmed);
            }
            Ok(Some(result))
        } else {
            Ok(None)
        }
    }

    /// Reads next submission from stdin, using [`CrosstermTerminalIo`] + [`InteractiveCliPromptSession`]
    /// when stdin is an interactive terminal and falling back to line-buffered `read_from` for pipes.
    ///
    /// # Errors
    /// Returns an error if reading from stdin fails.
    pub fn read_next_submission(&mut self, prompt: &str) -> io::Result<Option<String>> {
        if io::IsTerminal::is_terminal(&io::stdin()) {
            let mut terminal = CrosstermTerminalIo::new_stdio();
            return self.read_interactive_session(&mut terminal);
        }
        let stdin = io::stdin();
        let mut lock = stdin.lock();
        self.read_from(&mut lock, prompt)
    }
}
