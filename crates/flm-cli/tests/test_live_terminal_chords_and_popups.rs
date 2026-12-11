// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L133.B.1`:
//! - Live `CrosstermTerminalIo` ANSI/Kitty byte-stream backend (`\x1b[?2004h`, `\x1b[>1u`)
//! - Bracketed paste (`\x1b[200~`..`\x1b[201~`) collapsing pastes `> 5` lines into `[Pasted N lines #1]`
//! - Kitty keyboard protocol (`\x1b[13;2u` `Shift+Enter`, `\x1b[9;2u` `Shift+Tab`) & 2D cursor editing
//! - Live `@` / `/` / `Ctrl+P` popup filtering (`Up`, `Down`, `Tab`, `Enter`, `Escape`)
//! - `!` inline shell mode toggle and `!command` submission
//! - `Ctrl+X E` external `$EDITOR` launch and raw-mode lifecycle restoration.
#![cfg(test)]

use std::{io::Cursor, str::FromStr, sync::Arc};

use flm_chat::interaction::SimulatedClock;
use flm_cli::repl_editor::raw_terminal_io::{
    BRACKETED_PASTE_BEGIN, BRACKETED_PASTE_DISABLE, BRACKETED_PASTE_ENABLE, BRACKETED_PASTE_END,
    ComposerPopupKind, CrosstermTerminalIo, ExternalEditorRunner, InteractiveCliPromptSession,
    KITTY_KEYBOARD_DISABLE, KITTY_KEYBOARD_ENABLE, ScriptedMemoryTerminalIo, TerminalInputEvent,
    TerminalIo,
};
use flm_config::{KeybindingConfig, Keystroke};

fn key(raw: &str) -> TerminalInputEvent {
    TerminalInputEvent::Key(Keystroke::from_str(raw).expect("valid keystroke"))
}

#[test]
fn crossterm_terminal_io_bracketed_paste_collapses_over_five_lines_and_emits_kitty_protocol() {
    let clock = Arc::new(SimulatedClock::new(0));
    let seven_lines = "line 1\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7";
    let mut raw_stream = Vec::new();
    raw_stream.extend_from_slice(b"Check: ");
    raw_stream.extend_from_slice(BRACKETED_PASTE_BEGIN.as_bytes());
    raw_stream.extend_from_slice(seven_lines.as_bytes());
    raw_stream.extend_from_slice(BRACKETED_PASTE_END.as_bytes());
    raw_stream.extend_from_slice(b"\r");

    let mut terminal = CrosstermTerminalIo::from_streams(Cursor::new(raw_stream), Vec::<u8>::new());
    let mut session = InteractiveCliPromptSession::new(
        KeybindingConfig::default(),
        clock,
        ExternalEditorRunner::new(),
    );

    let submitted = session
        .read_prompt(&mut terminal)
        .expect("CrosstermTerminalIo prompt session should succeed");

    let expected_expanded = format!("Check: {seven_lines}");
    assert_eq!(
        submitted.as_deref(),
        Some(expected_expanded.as_str()),
        "Submitted prompt must expand collapsed [Pasted 7 lines #1] placeholder on Enter"
    );
    assert_eq!(session.pasted_blocks().len(), 1);
    assert_eq!(session.pasted_blocks()[0].line_count, 7);
    assert_eq!(
        session.pasted_blocks()[0].placeholder,
        "[Pasted 7 lines #1]"
    );
    assert_eq!(
        session.expand_pasted_placeholders("Check: [Pasted 7 lines #1]"),
        expected_expanded,
        "expand_pasted_placeholders must restore the full 7-line payload"
    );

    assert!(!terminal.is_raw_mode());
    let output_str = String::from_utf8(terminal.into_writer()).expect("valid utf-8 output");
    assert!(
        output_str.contains("Check: [Pasted 7 lines #1]"),
        "Rendered terminal frame must show collapsed [Pasted 7 lines #1] placeholder: {output_str:?}"
    );
    assert!(
        output_str.contains(BRACKETED_PASTE_ENABLE) && output_str.contains(KITTY_KEYBOARD_ENABLE),
        "enter_raw_mode must emit bracketed paste and Kitty keyboard protocol enable sequences"
    );
    assert!(
        output_str.contains(KITTY_KEYBOARD_DISABLE) && output_str.contains(BRACKETED_PASTE_DISABLE),
        "leave_raw_mode must emit Kitty keyboard protocol and bracketed paste disable sequences"
    );
}

#[test]
fn kitty_keyboard_shift_enter_and_2d_vertical_cursor_navigation() {
    let clock = Arc::new(SimulatedClock::new(0));
    // Send via live CrosstermTerminalIo byte stream:
    // "alpha" + Kitty Shift+Enter (`\x1b[13;2u`) + "beta_long" + Kitty Shift+Enter + "gamma"
    // Then CSI Up (`\x1b[A`), CSI Up (`\x1b[A`), Right (`\x1b[C`), insert 'X', then Enter (`\r`).
    let mut raw_stream = Vec::new();
    raw_stream.extend_from_slice(b"alpha\x1b[13;2ubeta_long\x1b[13;2ugamma");
    // Currently at row 2, col 5 ("gamma|").
    // Move Up to row 1 ("beta_long"), col 5 ("beta_|long").
    raw_stream.extend_from_slice(b"\x1b[A");
    // Move Up to row 0 ("alpha"), col 5 ("alpha|").
    raw_stream.extend_from_slice(b"\x1b[A");
    // Move Down to row 1 ("beta_long"), col 5 ("beta_|long") and insert '!'.
    raw_stream.extend_from_slice(b"\x1b[B!");
    // Submit with Enter.
    raw_stream.extend_from_slice(b"\r");

    let mut terminal = CrosstermTerminalIo::from_streams(Cursor::new(raw_stream), Vec::<u8>::new());
    let mut session = InteractiveCliPromptSession::new(
        KeybindingConfig::default(),
        clock,
        ExternalEditorRunner::new(),
    );

    let submitted = session
        .read_prompt(&mut terminal)
        .expect("2D cursor editing session must succeed");
    assert_eq!(
        submitted.as_deref(),
        Some("alpha\nbeta_!long\ngamma"),
        "Kitty Shift+Enter must insert newlines without submitting and Up/Down must navigate 2D lines"
    );
}

#[test]
fn live_slash_at_mention_and_ctrl_p_popup_filtering_and_navigation() {
    let clock = Arc::new(SimulatedClock::new(0));
    let events = vec![
        // 1. Type `/comp` to filter slash commands to `/compact`, accept with Tab
        key("/"),
        key("c"),
        key("o"),
        key("m"),
        key("p"),
        key("tab"),
        // 2. Type `@raw` to filter @mentions to `@crates/flm-cli/src/raw_terminal_io.rs`, accept with Enter
        key("@"),
        key("r"),
        key("a"),
        key("w"),
        key("enter"),
        // 3. Open Ctrl+P command palette, filter by `time`, navigate Down/Up, accept with Enter
        key("ctrl+p"),
        key("t"),
        key("i"),
        key("m"),
        key("e"),
        key("down"),
        key("up"),
        key("enter"),
        // 4. Finally press Enter to submit the completed prompt
        key("enter"),
    ];

    let mut terminal = ScriptedMemoryTerminalIo::new(events, clock.clone());
    let mut session = InteractiveCliPromptSession::new(
        KeybindingConfig::default(),
        clock,
        ExternalEditorRunner::new(),
    );

    let submitted = session
        .read_prompt(&mut terminal)
        .expect("popup filtering session must succeed");
    assert_eq!(
        submitted.as_deref(),
        Some("/compact @crates/flm-cli/src/raw_terminal_io.rs"),
        "Slash and @mention popups must replace tokens on Tab/Enter before final prompt submission"
    );
    assert_eq!(
        session.last_accepted_popup_item(),
        Some("session:timeline"),
        "Ctrl+P command palette must filter and accept 'session:timeline'"
    );
}

#[test]
fn inline_shell_mode_toggle_and_ctrl_x_e_external_editor_launch() {
    let clock = Arc::new(SimulatedClock::new(0));
    let mut terminal = ScriptedMemoryTerminalIo::new(Vec::new(), clock.clone());
    #[cfg(windows)]
    let editor = ExternalEditorRunner::with_command(
        "powershell",
        vec![
            "-NoProfile".to_owned(),
            "-Command".to_owned(),
            "Set-Content -Value 'cargo test --workspace' -Path".to_owned(),
        ],
    );
    #[cfg(not(windows))]
    let editor = ExternalEditorRunner::with_command(
        "/bin/sh",
        vec![
            "-c".to_owned(),
            "printf 'cargo test --workspace\\n' > \"$1\"".to_owned(),
            "sh".to_owned(),
        ],
    );
    let mut session = InteractiveCliPromptSession::new(KeybindingConfig::default(), clock, editor);

    // 1. Press `!` on empty buffer -> enables inline shell mode
    assert!(!session.is_inline_shell_mode());
    let res = session
        .process_event(&mut terminal, key("!"))
        .expect("toggle shell mode on");
    assert!(res.is_none());
    assert!(session.is_inline_shell_mode());

    // 2. Press `Backspace` on empty buffer -> exits inline shell mode
    session
        .process_event(&mut terminal, key("backspace"))
        .expect("toggle shell mode off via backspace");
    assert!(!session.is_inline_shell_mode());

    // 3. Re-enter `!` inline shell mode, then launch external $EDITOR via `Ctrl+X E` (`ctrl+x` then `e`)
    session
        .process_event(&mut terminal, key("!"))
        .expect("re-enable shell mode");
    assert!(session.is_inline_shell_mode());

    session
        .process_event(&mut terminal, key("ctrl+x"))
        .expect("leader key ctrl+x");
    session
        .process_event(&mut terminal, key("e"))
        .expect("ctrl+x e launches external editor");

    assert_eq!(
        session.engine.buffer.text(),
        "cargo test --workspace",
        "Ctrl+X E must populate composer buffer with external $EDITOR output"
    );

    // 4. Submit while inline shell mode is active -> prefixes `!` and records last_shell_command
    let submitted = session
        .process_event(&mut terminal, key("enter"))
        .expect("submit shell command");
    assert_eq!(submitted.as_deref(), Some("!cargo test --workspace"));
    assert_eq!(session.last_shell_command(), Some("cargo test --workspace"));
    assert!(!session.is_inline_shell_mode());

    // Verify popup kind enum is accessible and tested
    assert_eq!(session.popup.active_kind, None::<ComposerPopupKind>);
}
