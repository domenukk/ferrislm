// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L84.J.2`: `flm-chat::interaction::InteractionEngine`,
//! 2-step chord state machine with `SimulatedClock`, double-`Esc` `/rewind` window,
//! taint-aware HITL confirmation locks (`TurnTaint > Trusted`), prompt stash stack (`Ctrl+S`/`Ctrl+U`),
//! incremental reverse history search (`Ctrl+R`), slash completion, and modal Vim mode.
#![cfg(test)]

use std::{str::FromStr, sync::Arc};

use flm_chat::interaction::{
    InteractionEffect, InteractionEngine, InteractionTurnTaint, SimulatedClock, VimEditMode,
};
use flm_config::{
    KeyAction, KeyContext, KeyHostPlatform, KeybindingConfig, Keystroke, SessionExecutionMode,
};

fn stroke(raw: &str) -> Keystroke {
    Keystroke::from_str(raw).expect("valid keystroke")
}

#[test]
fn resolves_two_step_chords_and_timeout_deterministically_with_simulated_clock() {
    let clock = Arc::new(SimulatedClock::new(1_000));
    let mut engine = InteractionEngine::new(
        KeybindingConfig::default(),
        KeyHostPlatform::TerminalCli,
        clock.clone(),
    );

    engine.buffer.set_text("draft for external editor", None);

    // Step 1: Ctrl+X -> ChordPending("ctrl+x")
    let effect1 = engine.handle_keystroke(stroke("ctrl+x"));
    assert_eq!(
        effect1,
        InteractionEffect::ChordPending {
            prefix: "ctrl+x".to_owned()
        }
    );

    // Advance clock by 400ms (within 1000ms chord_timeout_ms) -> Ctrl+E opens external editor
    clock.advance_ms(400);
    let effect2 = engine.handle_keystroke(stroke("ctrl+e"));
    assert_eq!(
        effect2,
        InteractionEffect::OpenExternalEditor {
            draft: "draft for external editor".to_owned(),
            cursor_byte: "draft for external editor".len(),
        }
    );

    // Now test chord timeout (> 1000ms): Ctrl+X followed by 1200ms delay expires prefix
    let effect3 = engine.handle_keystroke(stroke("ctrl+x"));
    assert!(matches!(effect3, InteractionEffect::ChordPending { .. }));
    clock.advance_ms(1_200);
    let effect4 = engine.handle_keystroke(stroke("a"));
    assert!(matches!(effect4, InteractionEffect::BufferMutated { .. }));
    assert_eq!(engine.buffer.text(), "draft for external editora");
}

#[test]
fn double_escape_within_400ms_opens_4_way_rewind_picker() {
    let clock = Arc::new(SimulatedClock::new(5_000));
    let mut engine = InteractionEngine::new(
        KeybindingConfig::default(),
        KeyHostPlatform::TerminalCli,
        clock.clone(),
    );

    // Single Esc followed by 500ms (> 400ms window) then Esc does NOT trigger rewind picker
    let first = engine.handle_keystroke(stroke("escape"));
    assert!(matches!(first, InteractionEffect::BufferMutated { .. }));
    clock.advance_ms(500);
    let second_late = engine.handle_keystroke(stroke("escape"));
    assert!(matches!(
        second_late,
        InteractionEffect::BufferMutated { .. }
    ));

    // Rapid second Esc within 250ms (< 400ms window) opens 4-way rewind picker and activates DiffAndRewind context
    clock.advance_ms(250);
    let rewind = engine.handle_keystroke(stroke("escape"));
    assert_eq!(rewind, InteractionEffect::OpenRewindPicker);
    assert_eq!(
        engine.active_contexts_by_priority().first(),
        Some(&KeyContext::DiffAndRewind)
    );

    // Pressing '3' inside DiffAndRewind selects Code-Only rewind and closes DiffAndRewind context
    let code_only = engine.handle_keystroke(stroke("3"));
    assert_eq!(code_only, InteractionEffect::ExecuteRewindMode { mode: 3 });
}

#[test]
fn enforces_taint_aware_hitl_locks_on_confirm_always_and_yolo_mode() {
    let clock = Arc::new(SimulatedClock::new(0));
    let mut engine = InteractionEngine::new(
        KeybindingConfig::default(),
        KeyHostPlatform::TerminalCli,
        clock,
    );

    // Elevate turn taint to UntrustedContentTainted
    engine.set_turn_taint(InteractionTurnTaint::UntrustedContentTainted);
    engine.activate_context(KeyContext::Confirmation);

    // Pressing 'a' (ConfirmAlways) MUST be hard-blocked when tainted
    let blocked_always = engine.handle_keystroke(stroke("a"));
    assert!(
        matches!(
            blocked_always,
            InteractionEffect::TaintSafetyLocked {
                action: KeyAction::ConfirmAlways,
                ..
            }
        ),
        "expected TaintSafetyLocked for ConfirmAlways under taint, got: {blocked_always:?}"
    );
    // Confirmation context remains active because the decision was blocked
    assert!(
        engine
            .active_contexts_by_priority()
            .contains(&KeyContext::Confirmation)
    );

    // Pressing 'y' (ConfirmYes once) is permitted even when tainted
    let approved_once = engine.handle_keystroke(stroke("y"));
    assert_eq!(
        approved_once,
        InteractionEffect::ConfirmationDecision {
            approved: true,
            remember_for_session: false,
        }
    );

    // Now test Shift+Tab mode cycling: Standard -> PlanReadOnly is allowed,
    // but PlanReadOnly -> Yolo MUST be blocked while tainted!
    let to_plan = engine.handle_keystroke(stroke("shift+tab"));
    assert_eq!(
        to_plan,
        InteractionEffect::ExecutionModeCycled {
            new_mode: SessionExecutionMode::PlanReadOnly
        }
    );
    let blocked_yolo = engine.handle_keystroke(stroke("shift+tab"));
    assert!(
        matches!(
            blocked_yolo,
            InteractionEffect::TaintSafetyLocked {
                action: KeyAction::ChatCycleMode,
                ..
            }
        ),
        "expected TaintSafetyLocked when cycling into Yolo while tainted, got: {blocked_yolo:?}"
    );
    assert_eq!(engine.execution_mode(), SessionExecutionMode::PlanReadOnly);
}

#[test]
fn prompt_stash_and_reverse_history_search_preserve_drafts() {
    let clock = Arc::new(SimulatedClock::new(0));
    let mut engine = InteractionEngine::new(
        KeybindingConfig::default(),
        KeyHostPlatform::TerminalCli,
        clock,
    );

    // Submit two historical prompts
    engine.buffer.set_text("cargo test --workspace", None);
    assert_eq!(
        engine.handle_keystroke(stroke("enter")),
        InteractionEffect::SubmitPrompt {
            prompt: "cargo test --workspace".to_owned()
        }
    );
    engine.buffer.set_text("git status --short", None);
    assert_eq!(
        engine.handle_keystroke(stroke("enter")),
        InteractionEffect::SubmitPrompt {
            prompt: "git status --short".to_owned()
        }
    );

    // Type a draft, stash it with Ctrl+S, type another, pop with Ctrl+U
    engine
        .buffer
        .set_text("half-written refactoring prompt", Some(12));
    assert_eq!(
        engine.handle_keystroke(stroke("ctrl+s")),
        InteractionEffect::DraftStashed { stash_depth: 1 }
    );
    assert!(engine.buffer.is_empty());

    assert_eq!(
        engine.handle_keystroke(stroke("ctrl+u")),
        InteractionEffect::DraftPopped {
            text: "half-written refactoring prompt".to_owned(),
            cursor_byte: 12,
        }
    );

    // Start Ctrl+R reverse search from the unsubmitted draft, type "cargo", then press Escape to cancel
    assert!(matches!(
        engine.handle_keystroke(stroke("ctrl+r")),
        InteractionEffect::BufferMutated { .. }
    ));
    assert!(matches!(
        engine.handle_keystroke(stroke("c")),
        InteractionEffect::BufferMutated { .. }
    ));
    assert!(matches!(
        engine.handle_keystroke(stroke("a")),
        InteractionEffect::BufferMutated { .. }
    ));
    assert_eq!(engine.buffer.text(), "cargo test --workspace");

    // Pressing Escape in HistorySearch cancels and restores the exact pre-search draft and cursor!
    assert!(matches!(
        engine.handle_keystroke(stroke("escape")),
        InteractionEffect::BufferMutated { .. }
    ));
    assert_eq!(engine.buffer.text(), "half-written refactoring prompt");
    assert_eq!(engine.buffer.cursor_byte(), 12);
}

#[test]
fn multiline_continuation_and_vim_modal_editing_work_across_surfaces() {
    let clock = Arc::new(SimulatedClock::new(0));
    let cfg = KeybindingConfig {
        vim_mode: true,
        ..Default::default()
    };
    let mut engine = InteractionEngine::new(cfg, KeyHostPlatform::TerminalCli, clock);

    // Trailing backslash on Enter inserts newline instead of submitting
    engine.buffer.set_text("first line \\", None);
    let cont = engine.handle_keystroke(stroke("enter"));
    assert!(matches!(cont, InteractionEffect::BufferMutated { .. }));
    assert_eq!(engine.buffer.text(), "first line \\\n");

    // In vim_mode, Escape transitions Insert -> Normal without clearing buffer
    assert_eq!(engine.vim_mode_state(), VimEditMode::Insert);
    assert!(matches!(
        engine.handle_keystroke(stroke("escape")),
        InteractionEffect::BufferMutated { .. }
    ));
    assert_eq!(engine.vim_mode_state(), VimEditMode::Normal);
    assert_eq!(engine.buffer.text(), "first line \\\n");

    // Pressing '0' moves to start of line, 'i' returns to Insert mode
    assert!(matches!(
        engine.handle_keystroke(stroke("0")),
        InteractionEffect::BufferMutated { .. }
    ));
    assert!(matches!(
        engine.handle_keystroke(stroke("i")),
        InteractionEffect::BufferMutated { .. }
    ));
    assert_eq!(engine.vim_mode_state(), VimEditMode::Insert);
}

#[test]
fn subagent_navigation_undo_redo_and_which_key_chords_resolve_cleanly() {
    let clock = Arc::new(SimulatedClock::new(2_000));
    let mut engine = InteractionEngine::new(
        KeybindingConfig::default(),
        KeyHostPlatform::TerminalCli,
        clock.clone(),
    );

    // `?` on an empty composer buffer opens AppShortcutsHelp
    assert_eq!(
        engine.handle_keystroke(stroke("?")),
        InteractionEffect::HostUiAction {
            action: KeyAction::AppShortcutsHelp
        }
    );

    // Pressing `ctrl+x` enters pending prefix; after 400ms `should_show_which_key_overlay()` is true
    assert_eq!(
        engine.handle_keystroke(stroke("ctrl+x")),
        InteractionEffect::ChordPending {
            prefix: "ctrl+x".to_owned()
        }
    );
    assert!(!engine.is_which_key_visible());
    clock.advance_ms(400);
    assert!(engine.is_which_key_visible());
    let overlay = engine
        .poll_which_key_overlay()
        .expect("WhichKeyOverlay visible at 400ms");
    let hints = overlay.hints;
    assert!(
        hints
            .iter()
            .any(|h| h.action == KeyAction::SessionChildEnter && h.key_suffix == "down"),
        "expected down -> SessionChildEnter in Which-Key hints: {hints:?}"
    );
    assert!(
        hints
            .iter()
            .any(|h| h.action == KeyAction::MessagesUndo && h.key_suffix == "u"),
        "expected u -> MessagesUndo in Which-Key hints: {hints:?}"
    );

    // Complete `ctrl+x down` -> SessionChildEnter
    assert_eq!(
        engine.handle_keystroke(stroke("down")),
        InteractionEffect::HostUiAction {
            action: KeyAction::SessionChildEnter
        }
    );

    // Single-step `alt+]` and `alt+[` cycle sibling subagents
    assert_eq!(
        engine.handle_keystroke(stroke("alt+]")),
        InteractionEffect::HostUiAction {
            action: KeyAction::SessionChildNext
        }
    );
    assert_eq!(
        engine.handle_keystroke(stroke("alt+[")),
        InteractionEffect::HostUiAction {
            action: KeyAction::SessionChildPrev
        }
    );

    // `ctrl+x up` -> SessionParent
    assert!(matches!(
        engine.handle_keystroke(stroke("ctrl+x")),
        InteractionEffect::ChordPending { .. }
    ));
    assert_eq!(
        engine.handle_keystroke(stroke("up")),
        InteractionEffect::HostUiAction {
            action: KeyAction::SessionParent
        }
    );

    // `ctrl+x u` -> MessagesUndo, `ctrl+x r` -> MessagesRedo, `ctrl+x y` -> MessagesCopy, `ctrl+x c` -> SessionCompact
    for (second_key, expected_action) in [
        ("u", KeyAction::MessagesUndo),
        ("r", KeyAction::MessagesRedo),
        ("y", KeyAction::MessagesCopy),
        ("c", KeyAction::SessionCompact),
    ] {
        assert!(matches!(
            engine.handle_keystroke(stroke("ctrl+x")),
            InteractionEffect::ChordPending { .. }
        ));
        assert_eq!(
            engine.handle_keystroke(stroke(second_key)),
            InteractionEffect::HostUiAction {
                action: expected_action
            }
        );
    }

    // `ctrl+x g` -> SessionTimeline opens the rewind/timeline picker and activates DiffAndRewind context
    assert!(matches!(
        engine.handle_keystroke(stroke("ctrl+x")),
        InteractionEffect::ChordPending { .. }
    ));
    assert_eq!(
        engine.handle_keystroke(stroke("g")),
        InteractionEffect::OpenRewindPicker
    );
    assert_eq!(
        engine.active_contexts_by_priority().first(),
        Some(&KeyContext::DiffAndRewind)
    );
}

#[test]
fn leader_chords_and_400ms_which_key_overlay_work() {
    let clock = Arc::new(SimulatedClock::new(10_000));
    let mut engine = InteractionEngine::new(
        KeybindingConfig::default(),
        KeyHostPlatform::TerminalCli,
        clock.clone(),
    );

    // 1. Press <leader> (Ctrl+X) -> ChordPending, and before 400ms Which-Key overlay is NOT yet visible
    let pending = engine.handle_keystroke(stroke("ctrl+x"));
    assert_eq!(
        pending,
        InteractionEffect::ChordPending {
            prefix: "ctrl+x".to_owned()
        }
    );
    clock.advance_ms(250);
    assert!(!engine.is_which_key_visible());
    assert!(engine.poll_which_key_overlay().is_none());

    // 2. Advance to 400ms -> Which-Key overlay becomes visible with all L133.A.1 leader hints
    clock.advance_ms(150);
    assert!(engine.is_which_key_visible());
    let overlay = engine
        .poll_which_key_overlay()
        .expect("WhichKeyOverlay visible at 400ms");
    assert_eq!(overlay.leader_prefix, "ctrl+x");
    assert_eq!(overlay.elapsed_ms, 400);
    assert_eq!(overlay.delay_ms, 400);

    let actions_in_overlay: Vec<KeyAction> = overlay.hints.iter().map(|h| h.action).collect();
    for expected_action in [
        KeyAction::SessionChildEnter,
        KeyAction::SessionChildNext,
        KeyAction::SessionChildPrev,
        KeyAction::SessionParent,
        KeyAction::MessagesUndo,
        KeyAction::MessagesRedo,
        KeyAction::MessagesCopy,
        KeyAction::SessionCompact,
        KeyAction::SessionTimeline,
    ] {
        assert!(
            actions_in_overlay.contains(&expected_action),
            "expected {expected_action:?} in 400ms Which-Key overlay hints: {actions_in_overlay:?}"
        );
    }

    let tick_effect = engine.tick_which_key();
    assert!(matches!(
        tick_effect,
        Some(InteractionEffect::WhichKeyOverlayShown { .. })
    ));

    // 3. Pressing 'u' completes `Ctrl+X U` -> dispatches MessagesUndo and clears Which-Key overlay
    let undo_effect = engine.handle_keystroke(stroke("u"));
    assert_eq!(
        undo_effect,
        InteractionEffect::HostUiAction {
            action: KeyAction::MessagesUndo
        }
    );
    assert!(!engine.is_which_key_visible());

    // 4. Verify all remaining L133.A.1 leader chords and Alt+] / Alt+[ shortcuts
    let cases: &[(&[&str], KeyAction)] = &[
        (&["ctrl+x", "r"], KeyAction::MessagesRedo),
        (&["ctrl+x", "y"], KeyAction::MessagesCopy),
        (&["ctrl+x", "c"], KeyAction::SessionCompact),
        (&["ctrl+x", "g"], KeyAction::SessionTimeline),
        (&["ctrl+x", "down"], KeyAction::SessionChildEnter),
        (&["ctrl+x", "right"], KeyAction::SessionChildNext),
        (&["alt+]"], KeyAction::SessionChildNext),
        (&["ctrl+x", "left"], KeyAction::SessionChildPrev),
        (&["alt+["], KeyAction::SessionChildPrev),
        (&["ctrl+x", "up"], KeyAction::SessionParent),
    ];

    for (seq, expected_action) in cases {
        clock.advance_ms(20);
        let mut last_effect = InteractionEffect::Unhandled;
        for key_str in *seq {
            last_effect = engine.handle_keystroke(stroke(key_str));
        }
        if *expected_action == KeyAction::SessionTimeline {
            assert_eq!(
                last_effect,
                InteractionEffect::OpenRewindPicker,
                "chord sequence {seq:?} failed to dispatch OpenRewindPicker"
            );
        } else {
            assert_eq!(
                last_effect,
                InteractionEffect::HostUiAction {
                    action: *expected_action
                },
                "chord sequence {seq:?} failed to dispatch {expected_action:?}"
            );
        }
    }
}
