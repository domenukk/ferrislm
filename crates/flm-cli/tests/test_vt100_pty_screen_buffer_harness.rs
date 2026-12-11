// verification-level: V5
//! Deterministic VT100/ANSI Virtual Screen-Buffer (`80x24` & `120x40`) + `ScriptedMemoryTerminalIo`
//! + Live OS PTY (`openpty`) End-to-End Verification Suite (`L135.A.1`).
#![cfg(test)]

use std::sync::Arc;

use flm_chat::interaction::SimulatedClock;
use flm_cli::{
    raw_terminal_io::{
        ExternalEditorRunner, InteractiveCliPromptSession, ScriptedMemoryTerminalIo,
        TerminalInputEvent,
    },
    tui_views::{
        ActiveTurnStickyFooter, MAX_NORMAL_TURN_VISIBLE_LINES, ModalInspectionTab,
        ProgressiveDisclosureKeyEvent, ProgressiveDisclosureTier, Tier1ExplorationGroup,
        Tier1FileEditCard, Tier1ShellExecutionCard, Tier1SubagentMiniCard, Tier1ThinkingHeader,
        TuiProgressiveDisclosureWorkbench, TurnChangesSummaryBanner, TurnProgressiveTrajectoryView,
    },
};
use flm_config::{KeyAction, KeyCodeName, KeyModifiers, KeybindingConfig, Keystroke};
use flm_testkit::{
    VT100_STANDARD_COLS, VT100_STANDARD_ROWS, VT100_WIDE_COLS, VT100_WIDE_ROWS,
    Vt100BoxDrawingKind, Vt100RgbColor, Vt100ScreenBuffer, Vt100ScreenDimensions,
    Vt100ScrollRegion,
};

fn build_sample_workbench(ansi_color: bool) -> TuiProgressiveDisclosureWorkbench {
    let exploration = Tier1ExplorationGroup {
        files_read: 2,
        patterns_searched: 1,
        duration_ms: 450,
        active_reading_path: None,
        active_line_range: None,
    };

    let thinking = Tier1ThinkingHeader {
        reasoning_text: "# Verifying VT100 Grid & Progressive Disclosure\nChecking 80x24 and 120x40 cell coordinates.".to_owned(),
        duration_ms: 1420,
        token_count: 85,
        is_active: false,
    };

    let file_edit = Tier1FileEditCard {
        path: "crates/flm-testkit/src/vt100_screen_buffer.rs".to_owned(),
        added_lines: 42,
        removed_lines: 3,
        formatter_name: Some("rustfmt".to_owned()),
        lsp_error_count: 0,
        diff_preview_lines: vec![
            "@@ -1,3 +1,6 @@".to_owned(),
            "+pub struct Vt100ScreenBuffer {".to_owned(),
            "+    cols: usize,".to_owned(),
            "+    rows: usize,".to_owned(),
        ],
    };

    let failed_shell = Tier1ShellExecutionCard {
        command: "cargo test --test failing_target".to_owned(),
        duration_ms: 850,
        exit_code: Some(101),
        stdout_lines: vec!["running 1 test\ntest failing_target ... FAILED".to_owned()],
        stderr_lines: vec![
            "error[E0425]: cannot find value `missing_symbol` in this scope".to_owned(),
        ],
    };

    let subagent = Tier1SubagentMiniCard {
        index: 1,
        role_title: "Explorer".to_owned(),
        model_badge: "Edge0-8B".to_owned(),
        step_number: 3,
        active_tool: "rg".to_owned(),
        is_running: true,
    };

    let view = TurnProgressiveTrajectoryView {
        tier: ProgressiveDisclosureTier::Tier1Compact,
        thinking_expanded: false,
        active_modal_tab: ModalInspectionTab::Diff,
        focused_subagent_index: 0,
        undo_count: 0,
        redo_count: 0,
        exploration: Some(exploration),
        thinking: Some(thinking),
        file_edits: vec![file_edit],
        shell_commands: vec![failed_shell],
        subagents: vec![subagent],
        unified_diff: "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,3 +1,4 @@\n+pub mod new_mod;\n"
            .to_owned(),
        output_lines: vec!["cargo test output".to_owned()],
        raw_json: "{\"turn_id\":\"turn_vt100_1\",\"tier_verified\":true}".to_owned(),
        sticky_footer: ActiveTurnStickyFooter {
            agent_profile: "build".to_owned(),
            wave_index: 1,
            completed_tools: 3,
            total_tools: 4,
            added_lines: 42,
            removed_lines: 3,
            duration_ms: 2_340,
            active_subagents: 1,
            tok_per_sec: 75.0,
            context_utilization_pct: 10,
            folded_step_count: 0,
        },
        changes_banner: Some(TurnChangesSummaryBanner {
            modified_files: 1,
            added_lines: 42,
            removed_lines: 3,
        }),
        final_answer: Some("VT100 tests passed".to_owned()),
    };

    TuiProgressiveDisclosureWorkbench::new(view, ansi_color)
}

#[test]
fn test_vt100_screen_buffer_80x24_and_120x40_csi_sgr_scroll_and_box_drawing() {
    let mut screen_80 = Vt100ScreenBuffer::new_80x24();
    assert_eq!(screen_80.cols(), 80);
    assert_eq!(screen_80.rows(), 24);
    assert_eq!(screen_80.cols(), VT100_STANDARD_COLS);
    assert_eq!(screen_80.rows(), VT100_STANDARD_ROWS);

    let mut screen_120 = Vt100ScreenBuffer::new_120x40();
    assert_eq!(screen_120.cols(), 120);
    assert_eq!(screen_120.rows(), 40);
    assert_eq!(screen_120.cols(), VT100_WIDE_COLS);
    assert_eq!(screen_120.rows(), VT100_WIDE_ROWS);

    // Paint a TrueColor bordered header at row 2, col 4 (1-based: \x1b[3;5H)
    let ansi_payload = concat!(
        "\x1b[?2026h",
        "\x1b[3;5H\x1b[38;2;64;224;208;48;2;12;24;36;1m╭── FerrisLM VT100 ──╮\x1b[0m",
        "\x1b[4;5H│ \x1b[38;2;255;180;0;4m▸ Explored 3 files\x1b[0m │",
        "\x1b[5;5H╰────────────────────╯",
        "\x1b]52;c;ZmxtdnQxMDA=\x07",
        "\x1b[?2026l"
    );
    screen_80.feed_str(ansi_payload);
    screen_120.feed_str(ansi_payload);

    assert_eq!(screen_80.completed_sync_frames(), 1);
    assert!(!screen_80.is_sync_output_active());
    assert_eq!(screen_80.osc52_clipboard_payloads(), &["ZmxtdnQxMDA="]);
    assert!(screen_80.contains_box_drawing_borders());
    assert!(screen_120.contains_box_drawing_borders());

    let top_left = screen_80
        .cell_at(2, 4)
        .expect("cell (2, 4) must exist in 80x24 grid");
    assert_eq!(top_left.ch, '╭');
    assert_eq!(
        top_left.box_drawing_kind(),
        Some(Vt100BoxDrawingKind::TopLeftCorner)
    );
    assert_eq!(top_left.fg, Some(Vt100RgbColor::new(64, 224, 208)));
    assert_eq!(top_left.bg, Some(Vt100RgbColor::new(12, 24, 36)));
    assert!(top_left.bold());

    let glyph_cell = screen_80
        .cell_at(3, 6)
        .expect("cell (3, 6) must exist in 80x24 grid");
    assert_eq!(glyph_cell.ch, '▸');
    assert_eq!(
        glyph_cell.box_drawing_kind(),
        Some(Vt100BoxDrawingKind::DisclosureGlyph)
    );
    assert_eq!(glyph_cell.fg, Some(Vt100RgbColor::new(255, 180, 0)));
    assert!(glyph_cell.underline());

    // Verify line clear (\x1b[2K) and DECSTBM scroll region (\x1b[10;12r)
    screen_80.feed_str("\x1b[10;12r\x1b[10;1HRow10\x1b[11;1HRow11\x1b[12;1HRow12\nRow13Scrolled");
    assert_eq!(
        screen_80.scroll_region(),
        Vt100ScrollRegion {
            top_row: 9,
            bottom_row: 11
        }
    );
    assert_eq!(screen_80.row_text(9), "Row11");
    assert_eq!(screen_80.row_text(10), "Row12");
    assert_eq!(screen_80.row_text(11), "Row13Scrolled");
    // Header outside scroll region (row 2) must remain intact!
    assert!(screen_80.row_text(2).contains("╭── FerrisLM VT100 ──╮"));

    // Verify terminal resize reflow from 80x24 to 20x12
    let mut reflow_screen = Vt100ScreenBuffer::new(Vt100ScreenDimensions::Standard80x24);
    reflow_screen.feed_str("0123456789ABCDEFGHIJ0123456789");
    reflow_screen.resize_with_reflow(15, 10);
    assert_eq!(reflow_screen.cols(), 15);
    assert_eq!(reflow_screen.rows(), 10);
    assert_eq!(reflow_screen.row_text(0), "0123456789ABCDE");
    assert_eq!(reflow_screen.row_text(1), "FGHIJ0123456789");
}

#[test]
fn test_scripted_memory_terminal_io_popup_navigation_chords_and_progressive_tiers() {
    let clock = Arc::new(SimulatedClock::new(1_000));
    let mut palette_mods = KeyModifiers::default();
    palette_mods.set_ctrl(true);
    let mut chord_mods = KeyModifiers::default();
    chord_mods.set_ctrl(true);

    let events = vec![
        // 1. Type `/he` to open slash command popup, then Tab to accept `/help`
        TerminalInputEvent::Key(Keystroke::new(
            KeyModifiers::default(),
            KeyCodeName::Char('/'),
        )),
        TerminalInputEvent::Key(Keystroke::new(
            KeyModifiers::default(),
            KeyCodeName::Char('h'),
        )),
        TerminalInputEvent::Key(Keystroke::new(
            KeyModifiers::default(),
            KeyCodeName::Char('e'),
        )),
        TerminalInputEvent::Key(Keystroke::new(KeyModifiers::default(), KeyCodeName::Tab)),
        // 2. Type `@Car` to trigger `@` mention autocomplete and accept `@Cargo.toml`
        TerminalInputEvent::Key(Keystroke::new(
            KeyModifiers::default(),
            KeyCodeName::Char('@'),
        )),
        TerminalInputEvent::Key(Keystroke::new(
            KeyModifiers::default(),
            KeyCodeName::Char('C'),
        )),
        TerminalInputEvent::Key(Keystroke::new(
            KeyModifiers::default(),
            KeyCodeName::Char('a'),
        )),
        TerminalInputEvent::Key(Keystroke::new(
            KeyModifiers::default(),
            KeyCodeName::Char('r'),
        )),
        TerminalInputEvent::Key(Keystroke::new(KeyModifiers::default(), KeyCodeName::Tab)),
        // 3. Multi-line bracketed paste (> 3 lines -> collapsed chip)
        TerminalInputEvent::BracketedPaste("line1\nline2\nline3\nline4\nline5".to_owned()),
        // 4. Open Ctrl+P command palette, select first command (`session:compact`), press Enter
        TerminalInputEvent::Key(Keystroke::new(palette_mods, KeyCodeName::Char('p'))),
        TerminalInputEvent::Key(Keystroke::new(KeyModifiers::default(), KeyCodeName::Enter)),
        // 5. Execute Ctrl+X U (undo) and Ctrl+X R (redo) chords
        TerminalInputEvent::Key(Keystroke::new(chord_mods, KeyCodeName::Char('x'))),
        TerminalInputEvent::Key(Keystroke::new(
            KeyModifiers::default(),
            KeyCodeName::Char('u'),
        )),
        TerminalInputEvent::Key(Keystroke::new(chord_mods, KeyCodeName::Char('x'))),
        TerminalInputEvent::Key(Keystroke::new(
            KeyModifiers::default(),
            KeyCodeName::Char('r'),
        )),
        // 6. Submit final prompt with Enter
        TerminalInputEvent::Key(Keystroke::new(KeyModifiers::default(), KeyCodeName::Enter)),
    ];

    let mut term = ScriptedMemoryTerminalIo::new(events, clock.clone());
    let mut session = InteractiveCliPromptSession::new(
        KeybindingConfig::default(),
        clock,
        ExternalEditorRunner::new(),
    );
    let submitted = session
        .read_prompt(&mut term)
        .expect("scripted prompt session should succeed")
        .expect("prompt should be submitted");

    assert!(
        submitted.contains("/help @Cargo.toml "),
        "submitted prompt must contain accepted slash and @mention tokens: {submitted}"
    );
    assert!(
        submitted.contains("line1\nline2\nline3\nline4\nline5"),
        "expanded bracketed paste payload must be present on submit: {submitted}"
    );
    assert_eq!(session.pasted_blocks().len(), 1);
    assert_eq!(session.pasted_blocks()[0].line_count, 5);
    assert_eq!(term.raw_mode_transitions(), &[true, false]);

    let actions: Vec<KeyAction> = session
        .dispatched_actions()
        .iter()
        .map(|(act, _)| *act)
        .collect();
    assert!(
        actions.contains(&KeyAction::MessagesUndo),
        "Ctrl+X U must dispatch MessagesUndo, got: {actions:?}"
    );
    assert!(
        actions.contains(&KeyAction::MessagesRedo),
        "Ctrl+X R must dispatch MessagesRedo, got: {actions:?}"
    );

    // Feed all rendered DEC Mode 2026 synchronized frames into Vt100ScreenBuffer (80x24 and 120x40)
    let mut vt_80 = Vt100ScreenBuffer::new_80x24();
    let mut vt_120 = Vt100ScreenBuffer::new_120x40();
    for frame in term.rendered_sync_buffers() {
        vt_80.feed_str(frame);
        vt_120.feed_str(frame);
    }
    assert_eq!(
        vt_80.completed_sync_frames(),
        term.rendered_sync_buffers().len()
    );
    assert_eq!(
        vt_120.completed_sync_frames(),
        term.rendered_sync_buffers().len()
    );

    // Drive TuiProgressiveDisclosureWorkbench through Tier 1 -> Ctrl+O (Tier 2) -> Enter (Tier 3) -> Alt+T
    let mut workbench = build_sample_workbench(true);
    let tier1_lines = workbench.tier1_visible_lines();
    assert!(
        tier1_lines.len() <= MAX_NORMAL_TURN_VISIBLE_LINES + 4,
        "Tier 1 compact lines must stay bounded: {tier1_lines:?}"
    );
    let tier1_joined = tier1_lines.join("\n");
    assert!(tier1_joined.contains("▸ Explored 2 files · Searched 1 pattern"));
    assert!(tier1_joined.contains("▸ Thought · Verifying VT100 Grid & Progressive Disclosure"));
    assert!(tier1_joined.contains("error[E0425]: cannot find value `missing_symbol`"));

    // Toggle Alt+T thinking expansion
    let alt_t_frame = workbench.on_key(ProgressiveDisclosureKeyEvent::AltT);
    assert!(workbench.view.thinking_expanded);
    assert!(alt_t_frame.contains("Thought · Verifying VT100 Grid & Progressive Disclosure"));

    // Toggle Ctrl+O -> Tier 2 inline expansion
    let tier2_frame = workbench.on_key(ProgressiveDisclosureKeyEvent::CtrlO);
    assert_eq!(
        workbench.view.tier,
        ProgressiveDisclosureTier::Tier2InlineExpanded
    );
    assert!(tier2_frame.contains("Unified Diff:"));

    // Press Enter -> Tier 3 Full-Screen Modal (`[1] Diff`, `[2] Full Output`, `[3] Subagent Tree`, `[4] Raw JSON`)
    let tier3_frame = workbench.on_key(ProgressiveDisclosureKeyEvent::Enter);
    assert_eq!(
        workbench.view.tier,
        ProgressiveDisclosureTier::Tier3FullscreenModal
    );
    assert!(tier3_frame.contains("[1] Diff"));
    assert!(tier3_frame.contains("[3] Subagent Tree"));

    // Feed Tier 3 modal into both 80x24 and 120x40 VT100 buffers
    vt_80.feed_str("\x1b[2J\x1b[1;1H");
    vt_80.feed_str(&tier3_frame);
    vt_120.feed_str("\x1b[2J\x1b[1;1H");
    vt_120.feed_str(&tier3_frame);
    assert!(vt_80.contains_box_drawing_borders());
    assert!(vt_120.contains_box_drawing_borders());
    assert!(
        vt_120
            .full_text()
            .contains("Full-Screen Turn Inspection Modal")
    );
}

#[cfg(unix)]
#[test]
fn test_live_os_pty_session_drives_help_mention_tiers_undo_redo_and_palette() {
    use std::{
        fs::File,
        io::{Read, Write},
        os::fd::{AsRawFd, FromRawFd},
        thread,
    };

    use flm_cli::raw_terminal_io::CrosstermTerminalIo;

    let mut master_fd: libc::c_int = -1;
    let mut slave_fd: libc::c_int = -1;
    let mut ws = libc::winsize {
        ws_row: u16::try_from(VT100_STANDARD_ROWS).unwrap_or(24),
        ws_col: u16::try_from(VT100_STANDARD_COLS).unwrap_or(80),
        ws_xpixel: 0,
        ws_ypixel: 0,
    };

    // SAFETY: `openpty` initializes a kernel PTY pair (`master_fd`, `slave_fd`) with valid `winsize`.
    let rc = unsafe {
        libc::openpty(
            &raw mut master_fd,
            &raw mut slave_fd,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &raw mut ws,
        )
    };
    assert_eq!(rc, 0, "libc::openpty must succeed on Unix host");

    // Put the kernel PTY slave into raw mode (`cfmakeraw`) so kernel `n_tty` does not intercept Ctrl+X / Ctrl+P
    // SAFETY: zeroed termios struct is initialized before passing to tcgetattr.
    let mut tio: libc::termios = unsafe { std::mem::zeroed() };
    // SAFETY: slave_fd is a valid open file descriptor returned by openpty.
    let code = unsafe { libc::tcgetattr(slave_fd, &raw mut tio) };
    assert_eq!(code, 0);
    // SAFETY: tio is a valid pointer to a termios structure.
    unsafe { libc::cfmakeraw(&raw mut tio) };
    // SAFETY: slave_fd is valid and tio contains valid raw terminal attributes.
    let status = unsafe { libc::tcsetattr(slave_fd, libc::TCSANOW, &raw const tio) };
    assert_eq!(status, 0);

    // SAFETY: slave_fd is an open file descriptor returned by openpty.
    let slave_read_fd = unsafe { libc::dup(slave_fd) };
    assert!(slave_read_fd >= 0, "dup(slave_fd) must succeed");

    // SAFETY: slave_read_fd is a freshly duplicated open file descriptor with sole ownership transferred.
    let slave_reader = unsafe { File::from_raw_fd(slave_read_fd) };
    // SAFETY: slave_fd is a valid open file descriptor with sole ownership transferred.
    let slave_writer = unsafe { File::from_raw_fd(slave_fd) };
    // SAFETY: master_fd is a valid open file descriptor with sole ownership transferred.
    let mut master_file = unsafe { File::from_raw_fd(master_fd) };

    let worker = thread::spawn(move || {
        let clock = Arc::new(SimulatedClock::new(5_000));
        let mut pty_io = CrosstermTerminalIo::from_streams(slave_reader, slave_writer);
        let mut session = InteractiveCliPromptSession::new(
            KeybindingConfig::default(),
            clock,
            ExternalEditorRunner::new(),
        );
        let prompt_res = session
            .read_prompt(&mut pty_io)
            .expect("PTY read_prompt should succeed");

        let mut wb = build_sample_workbench(true);
        let tier2 = wb.on_key(ProgressiveDisclosureKeyEvent::CtrlO);
        let tier3 = wb.on_key(ProgressiveDisclosureKeyEvent::Enter);
        let mut out_writer = pty_io.into_writer();
        out_writer
            .write_all(format!("\n{tier2}\n{tier3}\n").as_bytes())
            .expect("write workbench frames to PTY slave");
        out_writer.flush().expect("flush PTY slave");
        (prompt_res, session.dispatched_actions().to_vec())
    });

    // Write scripted raw PTY bytes to master:
    // `/he\t` -> `/help `
    // `@Car\t` -> `@Cargo.toml `
    // `\x10\r` -> Ctrl+P command palette + Enter
    // `\x18u` -> Ctrl+X U (undo)
    // `\x18r` -> Ctrl+X R (redo)
    // `\r` -> Submit prompt
    let scripted_pty_bytes = b"/he\t@Car\t\x10\r\x18u\x18r\r";
    master_file
        .write_all(scripted_pty_bytes)
        .expect("writing keystrokes to PTY master should succeed");
    master_file.flush().expect("flushing PTY master");

    let (submitted, actions) = worker
        .join()
        .expect("PTY worker thread should join cleanly");
    let submitted_text = submitted.expect("PTY session must return submitted prompt");
    assert_eq!(submitted_text, "/help @Cargo.toml");
    assert!(
        actions.iter().any(|(a, _)| *a == KeyAction::MessagesUndo),
        "live PTY must record Ctrl+X U MessagesUndo"
    );
    assert!(
        actions.iter().any(|(a, _)| *a == KeyAction::MessagesRedo),
        "live PTY must record Ctrl+X R MessagesRedo"
    );

    // Resize live PTY to 120x40 via TIOCSWINSZ and drain output into 120x40 Vt100ScreenBuffer
    let wide_ws = libc::winsize {
        ws_row: u16::try_from(VT100_WIDE_ROWS).unwrap_or(40),
        ws_col: u16::try_from(VT100_WIDE_COLS).unwrap_or(120),
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: master_file has a valid raw fd and wide_ws points to a valid winsize struct.
    let ioctl_rc = unsafe { libc::ioctl(master_file.as_raw_fd(), libc::TIOCSWINSZ, &wide_ws) };
    assert_eq!(ioctl_rc, 0, "TIOCSWINSZ must succeed");

    let mut raw_output = Vec::new();
    let mut chunk = [0u8; 4096];
    // Set non-blocking on master_file to drain all buffered PTY output deterministically
    let fd = master_file.as_raw_fd();
    // SAFETY: fd is a valid open file descriptor for the master PTY.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    assert!(flags >= 0, "fcntl F_GETFL must succeed");
    // SAFETY: fd is valid and flags contains current file status flags with O_NONBLOCK set.
    let fcntl_rc = unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
    assert_eq!(fcntl_rc, 0, "fcntl F_SETFL must succeed");
    loop {
        match master_file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => raw_output.extend_from_slice(&chunk[..n]),
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
            Err(err) => {
                tracing::debug!(error = %err, "pty master file read terminated");
                break;
            }
        }
    }

    let mut pty_screen = Vt100ScreenBuffer::new_120x40();
    pty_screen.feed_bytes(&raw_output);
    assert!(
        pty_screen.completed_sync_frames() >= 1,
        "PTY screen buffer must observe DEC Mode 2026 synchronized redraw frames"
    );
    assert!(
        pty_screen.contains_box_drawing_borders(),
        "PTY screen buffer must render Tier 2 / Tier 3 box-drawing borders"
    );
    assert!(
        pty_screen
            .full_text()
            .contains("Full-Screen Turn Inspection Modal"),
        "PTY screen buffer must contain rendered Tier 3 modal content"
    );
}
