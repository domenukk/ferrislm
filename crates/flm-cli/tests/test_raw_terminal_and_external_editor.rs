// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L84.J.3`: `TerminalIo`, `RawModeSessionGuard`,
//! `ScriptedMemoryTerminalIo`, `ExternalEditorRunner` (`Ctrl+G` / `Ctrl+X Ctrl+E`),
//! bracketed paste (`\x1b[200~...\x1b[201~`), and `InteractiveCliPromptSession`.
#![cfg(test)]

use std::{str::FromStr, sync::Arc};

use flm_chat::interaction::SimulatedClock;
use flm_cli::repl_editor::{
    ExternalEditorRunner, InteractiveCliPromptSession, RawModeSessionGuard,
    ScriptedMemoryTerminalIo, TerminalInputEvent, TerminalIo,
};
use flm_config::{KeybindingConfig, Keystroke};

fn key(raw: &str) -> TerminalInputEvent {
    TerminalInputEvent::Key(Keystroke::from_str(raw).expect("valid keystroke"))
}

#[test]
fn raw_mode_guard_restores_terminal_mode_on_drop_and_across_external_editor() {
    let clock = Arc::new(SimulatedClock::new(0));
    let events = vec![
        key("d"),
        key("r"),
        key("a"),
        key("f"),
        key("t"),
        // Trigger Ctrl+X Ctrl+E (2-step chord) within 200ms to launch external $EDITOR
        key("ctrl+x"),
        TerminalInputEvent::AdvanceClockMs(200),
        key("ctrl+e"),
        // Submit the edited prompt with Enter
        key("enter"),
    ];

    let mut terminal = ScriptedMemoryTerminalIo::new(events, clock.clone());

    // Use a hermetic shell/PowerShell script as `$EDITOR` to append to the temp draft file.
    #[cfg(not(windows))]
    let (win_script_guard, editor) = (
        None::<tempfile::TempDir>,
        ExternalEditorRunner::with_command(
            "/bin/sh",
            vec![
                "-c".to_owned(),
                "printf ' — edited in $EDITOR\\n' >> \"$1\"".to_owned(),
                "sh".to_owned(),
            ],
        ),
    );
    #[cfg(windows)]
    let (win_script_guard, editor) = {
        let script_dir = tempfile::tempdir().expect("tempdir for windows editor script");
        let script_path = script_dir.path().join("edit_draft.ps1");
        // Prefix UTF-8 BOM so Windows PowerShell 5.1 parses the em-dash verbatim.
        let ps_body = "\u{FEFF}param([string]$p)\r\nAdd-Content -LiteralPath $p -Value ' — edited in $EDITOR' -NoNewline -Encoding UTF8\r\n";
        std::fs::write(&script_path, ps_body).expect("write windows editor script");
        let runner = ExternalEditorRunner::with_command(
            "powershell",
            vec![
                "-NoProfile".to_owned(),
                "-ExecutionPolicy".to_owned(),
                "Bypass".to_owned(),
                "-File".to_owned(),
                script_path.to_string_lossy().into_owned(),
            ],
        );
        (Some(script_dir), runner)
    };
    assert!(win_script_guard.as_ref().is_none_or(|d| d.path().is_dir()));

    let mut session = InteractiveCliPromptSession::new(KeybindingConfig::default(), clock, editor);
    let submitted = session
        .read_prompt(&mut terminal)
        .expect("interactive session must succeed");

    assert_eq!(
        submitted.as_deref(),
        Some("draft — edited in $EDITOR"),
        "external editor output must replace composer buffer and submit cleanly"
    );

    // Verify raw-mode transitions:
    // 1. enter_raw_mode at session start (true)
    // 2. leave_raw_mode before spawning external editor (false)
    // 3. enter_raw_mode after external editor exits (true)
    // 4. leave_raw_mode at session exit (false)
    assert_eq!(
        terminal.raw_mode_transitions(),
        &[true, false, true, false],
        "ExternalEditorRunner and RawModeSessionGuard must cleanly suspend and restore raw mode"
    );
    assert!(!terminal.is_raw_mode());
}

#[test]
fn bracketed_paste_with_embedded_newlines_does_not_prematurely_submit() {
    let clock = Arc::new(SimulatedClock::new(0));
    let events = vec![
        TerminalInputEvent::BracketedPaste("line 1\nline 2\nline 3".to_owned()),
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
        .expect("bracketed paste session must succeed");
    assert_eq!(submitted.as_deref(), Some("line 1\nline 2\nline 3"));
    assert!(!terminal.is_raw_mode());
}

#[test]
fn raw_mode_guard_clears_active_flag_on_early_drop() {
    let clock = Arc::new(SimulatedClock::new(0));
    let mut terminal = ScriptedMemoryTerminalIo::new(Vec::new(), clock);
    let flag = terminal.raw_mode_flag();
    {
        let _guard = RawModeSessionGuard::enter(&mut terminal, flag).expect("enter");
        assert!(terminal.is_raw_mode());
    }
    assert!(
        !terminal.is_raw_mode(),
        "Drop on RawModeSessionGuard must clear active raw-mode flag"
    );
}
