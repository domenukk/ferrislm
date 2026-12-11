//! `KeyAction` dispatch, modal routing, and Which-Key overlay evaluation (`Track L84.J.2`).

use flm_config::{KeyAction, KeyContext, SessionExecutionMode};

use super::{
    InteractionEffect, InteractionEngine, VimEditMode, WHICH_KEY_LEADER_DELAY_MS, WhichKeyHintItem,
    WhichKeyOverlay, buffer::needs_multiline_continuation,
};

impl InteractionEngine {
    /// Dispatches a resolved [`KeyAction`], enforcing taint-aware HITL confirmation gates and
    /// updating shared composer/history/stash state.
    pub fn dispatch_action(&mut self, action: KeyAction) -> InteractionEffect {
        let now_ms = self.clock.now_ms();
        match action {
            KeyAction::AppInterrupt => self.handle_app_interrupt(now_ms),
            KeyAction::AppExit => InteractionEffect::ExitApplication,

            // --- Chat Composer & Stash & History ---
            KeyAction::ChatSubmit => self.handle_chat_submit(),
            KeyAction::ChatNewline => {
                self.buffer.insert_char('\n');
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyAction::ChatCancelOrClear => self.handle_chat_cancel_or_clear(),
            KeyAction::ChatRewindPicker | KeyAction::SessionTimeline => {
                self.activate_context(KeyContext::DiffAndRewind);
                InteractionEffect::OpenRewindPicker
            }
            KeyAction::ChatCycleMode | KeyAction::ConfirmCycleMode => {
                self.handle_cycle_execution_mode(action)
            }
            KeyAction::ChatExternalEditor => InteractionEffect::OpenExternalEditor {
                draft: self.buffer.text().to_owned(),
                cursor_byte: self.buffer.cursor_byte(),
            },
            KeyAction::ChatStashPush => {
                if self
                    .stash
                    .push(self.buffer.text().to_owned(), self.buffer.cursor_byte())
                {
                    self.buffer.clear();
                }
                InteractionEffect::DraftStashed {
                    stash_depth: self.stash.len(),
                }
            }
            KeyAction::ChatStashPop => {
                if let Some((restored, cursor)) = self.stash.pop() {
                    self.buffer.set_text(restored.clone(), Some(cursor));
                    InteractionEffect::DraftPopped {
                        text: restored,
                        cursor_byte: self.buffer.cursor_byte(),
                    }
                } else {
                    InteractionEffect::Unhandled
                }
            }
            KeyAction::ChatHistoryPrev => {
                if let Some(prev) = self
                    .history
                    .navigate_up(self.buffer.text(), self.buffer.is_at_first_line())
                {
                    self.buffer.set_text(prev, None);
                }
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyAction::ChatHistoryNext => {
                if let Some(next) = self
                    .history
                    .navigate_down(self.buffer.text(), self.buffer.is_at_last_line())
                {
                    self.buffer.set_text(next, None);
                }
                InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                }
            }
            KeyAction::TaskBackground => {
                self.foreground_tool_running = false;
                InteractionEffect::PromoteForegroundToBackground
            }
            KeyAction::ChatQueueSteer => {
                let prompt = self.buffer.text().trim().to_owned();
                self.buffer.clear();
                InteractionEffect::QueueSteeringPrompt { prompt }
            }

            other => self.dispatch_modal_action(other),
        }
    }

    fn handle_chat_submit(&mut self) -> InteractionEffect {
        if needs_multiline_continuation(self.buffer.text()) {
            self.buffer.insert_char('\n');
            InteractionEffect::BufferMutated {
                text: self.buffer.text().to_owned(),
                cursor_byte: self.buffer.cursor_byte(),
            }
        } else {
            let submitted = self.buffer.text().trim().to_owned();
            self.history.record_submission(&submitted);
            self.buffer.clear();
            self.completions.dismiss();
            InteractionEffect::SubmitPrompt { prompt: submitted }
        }
    }

    fn handle_app_interrupt(&mut self, now_ms: u64) -> InteractionEffect {
        if self.foreground_tool_running {
            self.foreground_tool_running = false;
            self.last_sigint_ms = Some(now_ms);
            InteractionEffect::InterruptStage { stage: 1 }
        } else if self.turn_in_progress {
            self.turn_in_progress = false;
            self.last_sigint_ms = Some(now_ms);
            InteractionEffect::InterruptStage { stage: 2 }
        } else if let Some(prev_ms) = self.last_sigint_ms
            && now_ms.saturating_sub(prev_ms) <= self.config.double_sigint_exit_window_ms
        {
            InteractionEffect::ExitApplication
        } else {
            self.last_sigint_ms = Some(now_ms);
            self.buffer.clear();
            InteractionEffect::InterruptStage { stage: 1 }
        }
    }

    fn handle_chat_cancel_or_clear(&mut self) -> InteractionEffect {
        if self.config.vim_mode && self.vim_mode_state == VimEditMode::Insert {
            self.vim_mode_state = VimEditMode::Normal;
            return InteractionEffect::BufferMutated {
                text: self.buffer.text().to_owned(),
                cursor_byte: self.buffer.cursor_byte(),
            };
        }
        if self.turn_in_progress {
            self.turn_in_progress = false;
            self.foreground_tool_running = false;
            InteractionEffect::InterruptStage { stage: 2 }
        } else {
            self.buffer.clear();
            self.completions.dismiss();
            InteractionEffect::BufferMutated {
                text: String::new(),
                cursor_byte: 0,
            }
        }
    }

    fn handle_cycle_execution_mode(&mut self, action: KeyAction) -> InteractionEffect {
        let candidate_next = match self.execution_mode {
            SessionExecutionMode::Standard => SessionExecutionMode::PlanReadOnly,
            SessionExecutionMode::PlanReadOnly => SessionExecutionMode::Yolo,
            SessionExecutionMode::Yolo | SessionExecutionMode::Anonymous => {
                SessionExecutionMode::Standard
            }
        };
        if candidate_next == SessionExecutionMode::Yolo && self.turn_taint.is_tainted() {
            return InteractionEffect::TaintSafetyLocked {
                action,
                reason: format!(
                    "Cannot cycle into YOLO auto-approve mode while turn taint is {:?}",
                    self.turn_taint
                ),
            };
        }
        self.execution_mode = candidate_next;
        InteractionEffect::ExecutionModeCycled {
            new_mode: candidate_next,
        }
    }

    pub(super) fn dispatch_modal_action(&mut self, action: KeyAction) -> InteractionEffect {
        if let Some(effect) = self.dispatch_autocomplete_or_history_action(action) {
            return effect;
        }
        match action {
            // --- Taint-Gated HITL Confirmation ---
            KeyAction::ConfirmYes => {
                self.deactivate_context(KeyContext::Confirmation);
                InteractionEffect::ConfirmationDecision {
                    approved: true,
                    remember_for_session: false,
                }
            }
            KeyAction::ConfirmNo => {
                self.deactivate_context(KeyContext::Confirmation);
                InteractionEffect::ConfirmationDecision {
                    approved: false,
                    remember_for_session: false,
                }
            }
            KeyAction::ConfirmAlways => {
                if self.turn_taint.is_tainted() {
                    return InteractionEffect::TaintSafetyLocked {
                        action: KeyAction::ConfirmAlways,
                        reason: format!(
                            "Session-wide 'Always Approve' (a) is locked because active turn taint is {:?}",
                            self.turn_taint
                        ),
                    };
                }
                self.deactivate_context(KeyContext::Confirmation);
                InteractionEffect::ConfirmationDecision {
                    approved: true,
                    remember_for_session: true,
                }
            }

            // --- 4-Way Rewind ---
            KeyAction::RewindModeBoth => {
                self.deactivate_context(KeyContext::DiffAndRewind);
                InteractionEffect::ExecuteRewindMode { mode: 1 }
            }
            KeyAction::RewindModeConversationOnly => {
                self.deactivate_context(KeyContext::DiffAndRewind);
                InteractionEffect::ExecuteRewindMode { mode: 2 }
            }
            KeyAction::RewindModeCodeOnly => {
                self.deactivate_context(KeyContext::DiffAndRewind);
                InteractionEffect::ExecuteRewindMode { mode: 3 }
            }
            KeyAction::RewindModeSummarize => {
                self.deactivate_context(KeyContext::DiffAndRewind);
                InteractionEffect::ExecuteRewindMode { mode: 4 }
            }
            KeyAction::DiffClose => {
                self.deactivate_context(KeyContext::DiffAndRewind);
                InteractionEffect::HostUiAction { action }
            }

            other => InteractionEffect::HostUiAction { action: other },
        }
    }

    fn dispatch_autocomplete_or_history_action(
        &mut self,
        action: KeyAction,
    ) -> Option<InteractionEffect> {
        match action {
            // --- Autocomplete ---
            KeyAction::AutocompleteNext => {
                self.completions.select_next();
                Some(InteractionEffect::HostUiAction { action })
            }
            KeyAction::AutocompletePrev => {
                self.completions.select_prev();
                Some(InteractionEffect::HostUiAction { action })
            }
            KeyAction::AutocompleteDismiss => {
                self.completions.dismiss();
                Some(InteractionEffect::HostUiAction { action })
            }
            KeyAction::AutocompleteAccept => {
                if let Some((token_start, chosen)) = self.completions.accept_selected() {
                    let current = self.buffer.text().to_owned();
                    let cursor = self.buffer.cursor_byte().min(current.len());
                    let mut updated =
                        String::with_capacity(current.len() + chosen.replacement.len() + 1);
                    if let Some(prefix) = current.get(..token_start) {
                        updated.push_str(prefix);
                    }
                    updated.push_str(&chosen.replacement);
                    updated.push(' ');
                    let new_cursor = updated.len();
                    if let Some(suffix) = current.get(cursor..) {
                        updated.push_str(suffix);
                    }
                    self.buffer.set_text(updated, Some(new_cursor));
                }
                Some(InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                })
            }

            // --- HistorySearch (`Ctrl+R` / `Ctrl+S`) ---
            KeyAction::HistorySearchNext => {
                if let Some(matched) = self.history_search.next_older(&self.history) {
                    self.buffer.set_text(matched, None);
                }
                Some(InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                })
            }
            KeyAction::HistorySearchPrev => {
                if let Some(matched) = self.history_search.next_newer(&self.history) {
                    self.buffer.set_text(matched, None);
                }
                Some(InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                })
            }
            KeyAction::HistorySearchAccept => {
                self.history_search.active = false;
                let submitted = self.buffer.text().trim().to_owned();
                self.history.record_submission(&submitted);
                self.buffer.clear();
                Some(InteractionEffect::SubmitPrompt { prompt: submitted })
            }
            KeyAction::HistorySearchInsert => {
                self.history_search.active = false;
                Some(InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                })
            }
            KeyAction::HistorySearchCancel => {
                self.history_search.active = false;
                let draft = self.history_search.pre_search_draft.clone();
                let cursor = self.history_search.pre_search_cursor;
                self.buffer.set_text(draft, Some(cursor));
                Some(InteractionEffect::BufferMutated {
                    text: self.buffer.text().to_owned(),
                    cursor_byte: self.buffer.cursor_byte(),
                })
            }
            _ => None,
        }
    }

    /// Computes sorted [`WhichKeyHintItem`] candidates for any 2-step chord starting with `prefix_str` (e.g. `"ctrl+x"`).
    #[must_use]
    pub fn which_key_hints_for_prefix(&self, prefix_str: &str) -> Vec<WhichKeyHintItem> {
        let normalized_prefix = prefix_str.trim().to_ascii_lowercase();
        let mut hints: Vec<WhichKeyHintItem> = Vec::new();
        let mut seen_chords = std::collections::BTreeSet::new();
        for ctx in self.active_contexts_by_priority() {
            for (action, chords) in self.config.resolved_action_chords(ctx, self.platform) {
                for chord in chords {
                    if chord.steps.len() == 2
                        && let (Some(first), Some(second)) =
                            (chord.steps.first(), chord.steps.get(1))
                        && first.to_string().eq_ignore_ascii_case(&normalized_prefix)
                    {
                        let full_chord = chord.to_string();
                        if seen_chords.insert(full_chord.clone()) {
                            hints.push(WhichKeyHintItem {
                                key_suffix: second.to_string(),
                                full_chord,
                                action,
                                label: action.human_label().to_owned(),
                            });
                        }
                    }
                }
            }
        }
        hints.sort_by(|a, b| a.key_suffix.cmp(&b.key_suffix));
        hints
    }

    /// Evaluates whether the `<leader>` (`Ctrl+X`) Which-Key chord hint overlay should currently be shown
    /// (`elapsed_ms >= WHICH_KEY_LEADER_DELAY_MS` (`400ms`) and `elapsed_ms <= chord_timeout_ms`).
    #[must_use]
    pub fn poll_which_key_overlay(&self) -> Option<WhichKeyOverlay> {
        let now_ms = self.clock.now_ms();
        let (prefix_stroke, elapsed_ms) = self.chord_machine.active_prefix_with_elapsed(now_ms)?;
        if elapsed_ms < WHICH_KEY_LEADER_DELAY_MS {
            return None;
        }
        let leader_prefix = prefix_stroke.to_string();
        let hints = self.which_key_hints_for_prefix(&leader_prefix);
        if hints.is_empty() {
            return None;
        }
        Some(WhichKeyOverlay {
            leader_prefix,
            elapsed_ms,
            delay_ms: WHICH_KEY_LEADER_DELAY_MS,
            hints,
        })
    }

    /// Returns `true` when a `<leader>` (`Ctrl+X`) chord prefix has been held/waiting for at least `400ms`
    /// without yet expiring (`<= chord_timeout_ms`).
    #[must_use]
    pub fn is_which_key_visible(&self) -> bool {
        self.poll_which_key_overlay().is_some()
    }

    /// Timer tick entrypoint (`400ms` `<leader>` Which-Key overlay check). Returns
    /// `Some(InteractionEffect::WhichKeyOverlayShown { overlay })` when the pending leader prefix
    /// crosses `WHICH_KEY_LEADER_DELAY_MS`.
    pub fn tick_which_key(&mut self) -> Option<InteractionEffect> {
        self.poll_which_key_overlay()
            .map(|overlay| InteractionEffect::WhichKeyOverlayShown { overlay })
    }
}
