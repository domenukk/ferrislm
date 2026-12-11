// verification-level: V5
//! End-to-end tests for `Vt100Emulator`, `WebTerminalSession` `VT100` RPCs, and `InteractivePtySession`
//! driving real `/usr/bin/vim`, real `/usr/bin/python3` `input()`, `/bin/bash`, `DSR` queries, and `SIGWINCH` resizes.

#[cfg(unix)]
use std::{
    path::Path,
    time::{Duration, Instant},
};

use flm_agent::terminal::{
    FRAME_TYPE_VT100, VT100_FLAG_BOLD, VT100_FLAG_INVERSE, VT100_FLAG_ITALIC, VT100_FLAG_UNDERLINE,
    Vt100Color, Vt100CursorShape, Vt100Emulator, Vt100InputEvent, Vt100Key, Vt100Modifiers,
    Vt100MouseAction, Vt100MouseButton, Vt100MouseMode, WEB_RPC_VT100_FEED, WEB_RPC_VT100_INPUT,
    WEB_RPC_VT100_RESIZE, WEB_RPC_VT100_SNAPSHOT, dispatch_web_terminal_rpc,
};
#[cfg(unix)]
use flm_agent::terminal::{
    InteractivePtyConfig, InteractivePtySession, ProcessGroupRegistry, Vt100FrameSnapshot,
};

#[cfg(unix)]
fn wait_for_pty_predicate<F>(
    pty: &InteractivePtySession,
    timeout: Duration,
    pred: F,
) -> Result<Vt100FrameSnapshot, String>
where
    F: Fn(&Vt100FrameSnapshot) -> bool,
{
    let deadline = Instant::now() + timeout;
    loop {
        let snap = pty.snapshot();
        if pred(&snap) {
            return Ok(snap);
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting for PTY condition; alive={}, alt={}, exit={:?}, screen:\n{}",
                snap.process_alive,
                snap.alternate_screen,
                snap.exit_code,
                snap.plain_text()
            ));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn vt100_emulator_covers_alt_screen_styles_wide_scrollback_osc_dsr_and_input_modes() {
    let mut emu = Vt100Emulator::with_scrollback(40, 6, 100);

    // 1. Primary screen output + 24-bit TrueColor + bold/italic/underline/inverse + wide CJK cells.
    let rep0 = emu.process(
        b"\x1b[1;3;4;7;38;2;220;100;50;48;5;235mHDR\x1b[0m \xe4\xb8\xad\xe6\x96\x87\r\nprimary_keep\r\n",
    );
    assert_eq!(rep0.len(), 0);
    let s0 = emu.snapshot();
    assert_eq!(s0.frame_type, FRAME_TYPE_VT100);
    assert!(!s0.alternate_screen);
    let first_row = &s0.rows_data[0];
    assert_eq!(first_row[0].text, "HDR");
    assert_eq!(
        first_row[0].fg,
        Vt100Color::Rgb {
            r: 220,
            g: 100,
            b: 50
        }
    );
    assert_eq!(first_row[0].bg, Vt100Color::Idx { i: 235 });
    assert_eq!(
        first_row[0].flags,
        VT100_FLAG_BOLD | VT100_FLAG_ITALIC | VT100_FLAG_UNDERLINE | VT100_FLAG_INVERSE
    );
    assert!(s0.plain_text().contains("HDR 中文"));
    assert!(s0.plain_text().contains("primary_keep"));

    // 2. Enter alternate screen (`?1049h`), set DECCKM (`?1h`), bracketed paste (`?2004h`),
    //    SGR button-motion mouse (`?1002h?1006h`), beam cursor (`CSI 6 q`), OSC 2 title, OSC 52 clipboard, bell.
    let rep_alt = emu.process(
        b"\x1b[?1049h\x1b[?1h\x1b[?2004h\x1b[?1002h\x1b[?1006h\x1b[6 q\x1b]2;Vim - main.rs\x07\x1b]52;c;Y2xpcF9vawo=\x07\x07\x1b[3;8HALT_VIEW",
    );
    assert_eq!(rep_alt.len(), 0);
    let s_alt = emu.snapshot();
    assert!(s_alt.alternate_screen);
    assert!(s_alt.application_cursor);
    assert!(s_alt.bracketed_paste);
    assert_eq!(s_alt.mouse_mode, Vt100MouseMode::ButtonMotion);
    assert!(s_alt.sgr_mouse);
    assert_eq!(s_alt.cursor_shape, Vt100CursorShape::Bar);
    assert!(!s_alt.cursor_blink);
    assert_eq!(s_alt.title, "Vim - main.rs");
    assert_eq!(s_alt.clipboard_osc52.as_deref(), Some("clip_ok\n"));
    assert_eq!(s_alt.bell_count, 1);
    assert!(s_alt.plain_text().contains("ALT_VIEW"));
    assert!(!s_alt.plain_text().contains("primary_keep"));

    // 3. DSR 6 (`\x1b[6n`), DSR 5 (`\x1b[5n`), DA1 (`\x1b[c`), DA2 (`\x1b[>c`) replies.
    let replies = emu.process(b"\x1b[6n\x1b[5n\x1b[c\x1b[>c");
    let reply_str = String::from_utf8_lossy(&replies);
    // Cursor after "ALT_VIEW" (8 chars starting at row 3, col 8 -> 1-indexed row 3, col 16).
    assert!(
        reply_str.contains("\x1b[3;16R"),
        "got replies: {reply_str:?}"
    );
    assert!(reply_str.contains("\x1b[0n"));
    assert!(reply_str.contains("\x1b[?62;22c"));
    assert!(reply_str.contains("\x1b[>0;10;1c"));

    // 4. Input encoding under DECCKM + bracketed paste breakout scrub + SGR mouse.
    let up_bytes = emu.encode_input(&Vt100InputEvent::Key {
        key: Vt100Key::Up,
        modifiers: Vt100Modifiers::default(),
    });
    assert_eq!(up_bytes, b"\x1bOA");

    let ctrl_up = emu.encode_input(&Vt100InputEvent::Key {
        key: Vt100Key::Up,
        modifiers: Vt100Modifiers {
            shift: false,
            alt: false,
            ctrl: true,
        },
    });
    assert_eq!(ctrl_up, b"\x1b[1;5A");

    let pasted = emu.encode_input(&Vt100InputEvent::Paste {
        text: "safe\ninjected\x1b[201~breakout".to_owned(),
    });
    assert_eq!(pasted, b"\x1b[200~safe\rinjectedbreakout\x1b[201~");

    let mouse_press = emu.encode_input(&Vt100InputEvent::Mouse {
        action: Vt100MouseAction::Press,
        button: Vt100MouseButton::Left,
        col: 9,
        row: 4,
        modifiers: Vt100Modifiers::default(),
    });
    assert_eq!(mouse_press, b"\x1b[<0;10;5M");

    let mouse_release = emu.encode_input(&Vt100InputEvent::Mouse {
        action: Vt100MouseAction::Release,
        button: Vt100MouseButton::Left,
        col: 9,
        row: 4,
        modifiers: Vt100Modifiers::default(),
    });
    assert_eq!(mouse_release, b"\x1b[<0;10;5m");

    // 5. Exit alternate screen (`?1049l`) -> primary screen restored intact, then test scrollback!
    let exit_rep = emu.process(b"\x1b[?1049l\x1b[?1l");
    assert_eq!(exit_rep.len(), 0);
    let s_restored = emu.snapshot();
    assert!(!s_restored.alternate_screen);
    assert!(s_restored.plain_text().contains("primary_keep"));

    for idx in 0..12 {
        let line = format!("line_{idx:02}\r\n");
        let line_rep = emu.process(line.as_bytes());
        assert_eq!(line_rep.len(), 0);
    }
    let bottom_snap = emu.snapshot();
    assert!(bottom_snap.scrollback_len > 0);
    assert_eq!(bottom_snap.scrollback_offset, 0);
    assert!(bottom_snap.plain_text().contains("line_11"));

    emu.scroll_by(5);
    let scrolled_snap = emu.snapshot();
    assert!(scrolled_snap.scrollback_offset > 0);
    assert!(!scrolled_snap.cursor_visible);

    // Key press snaps scrollback back to live bottom (`scrollback_offset == 0`).
    let normal_up = emu.encode_input(&Vt100InputEvent::Key {
        key: Vt100Key::Up,
        modifiers: Vt100Modifiers::default(),
    });
    assert_eq!(normal_up, b"\x1b[A");
    assert_eq!(emu.snapshot().scrollback_offset, 0);
}

#[test]
fn web_terminal_session_vt100_rpcs_roundtrip_cleanly() {
    let resize_resp: serde_json::Value = serde_json::from_str(&dispatch_web_terminal_rpc(
        &serde_json::json!({
            "type": WEB_RPC_VT100_RESIZE,
            "request_id": 101,
            "cols": 72,
            "rows": 20
        })
        .to_string(),
    ))
    .expect("valid resize JSON");
    assert_eq!(resize_resp["status"], "ok");
    assert_eq!(resize_resp["frame"]["cols"], 72);
    assert_eq!(resize_resp["frame"]["rows"], 20);

    let feed_resp: serde_json::Value = serde_json::from_str(&dispatch_web_terminal_rpc(
        &serde_json::json!({
            "type": WEB_RPC_VT100_FEED,
            "request_id": 102,
            "text": "\x1b[?1049h\x1b[?1h\x1b[2;4HWASM_TUI_OK\x1b[6n"
        })
        .to_string(),
    ))
    .expect("valid feed JSON");
    assert_eq!(feed_resp["status"], "ok");
    assert_eq!(feed_resp["frame"]["alternate_screen"], true);
    assert_eq!(feed_resp["replies_utf8"], "\x1b[2;15R");
    let seq = feed_resp["frame"]["seq"].as_u64().expect("seq u64");

    let input_resp: serde_json::Value = serde_json::from_str(&dispatch_web_terminal_rpc(
        &serde_json::json!({
            "type": WEB_RPC_VT100_INPUT,
            "request_id": 103,
            "event": {
                "op": "key",
                "key": { "kind": "down" },
                "modifiers": { "shift": false, "alt": false, "ctrl": false }
            }
        })
        .to_string(),
    ))
    .expect("valid input JSON");
    assert_eq!(input_resp["encoded_utf8"], "\x1bOB");

    let idle_snap: serde_json::Value = serde_json::from_str(&dispatch_web_terminal_rpc(
        &serde_json::json!({
            "type": WEB_RPC_VT100_SNAPSHOT,
            "request_id": 104,
            "since_seq": seq + 100
        })
        .to_string(),
    ))
    .expect("valid idle snapshot JSON");
    assert!(idle_snap.get("frame").is_none());

    // Restore primary screen on shared session.
    let restore_resp = dispatch_web_terminal_rpc(
        &serde_json::json!({
            "type": WEB_RPC_VT100_FEED,
            "request_id": 105,
            "text": "\x1b[?1049l\x1b[?1l"
        })
        .to_string(),
    );
    assert!(restore_resp.contains("\"status\":\"ok\""));
}

#[cfg(unix)]
#[test]
fn real_vim_edits_and_saves_file_in_alternate_screen_over_interactive_pty() {
    let vim_bin = Path::new("/usr/bin/vim");
    assert!(vim_bin.exists(), "/usr/bin/vim must exist on test host");

    let tmp = tempfile::tempdir().expect("tempdir");
    let target_file = tmp.path().join("vim_vt100_e2e.txt");
    let registry = ProcessGroupRegistry::new();

    let cfg = InteractivePtyConfig::command(
        "/usr/bin/vim",
        vec![
            "-u".to_owned(),
            "NONE".to_owned(),
            "-N".to_owned(),
            "-n".to_owned(),
            target_file.to_string_lossy().into_owned(),
        ],
        tmp.path(),
        80,
        24,
    );
    let pty = InteractivePtySession::spawn(cfg, registry.clone()).expect("spawn vim in PTY");

    // Wait for Vim to enter the alternate screen (`?1049h`) and draw `~` buffer lines.
    let entered = wait_for_pty_predicate(&pty, Duration::from_secs(8), |s| {
        s.alternate_screen && s.plain_text().contains('~')
    })
    .expect("vim entered alternate screen");
    assert!(entered.alternate_screen);

    // Enter insert mode (`i`), type multi-word text, press `Escape`, then `:wq` + `Enter`.
    pty.write_raw(b"iHello from real VT100 Vim!")
        .expect("write insert text");
    let inserted_snap = wait_for_pty_predicate(&pty, Duration::from_secs(5), |s| {
        s.plain_text().contains("Hello from real VT100 Vim!")
    })
    .expect("inserted text visible on VT100 grid");
    assert!(inserted_snap.alternate_screen);

    pty.dispatch_input(&Vt100InputEvent::Key {
        key: Vt100Key::Escape,
        modifiers: Vt100Modifiers::default(),
    })
    .expect("send Escape");
    std::thread::sleep(Duration::from_millis(60));
    pty.write_raw(b":wq").expect("write :wq");
    pty.dispatch_input(&Vt100InputEvent::Key {
        key: Vt100Key::Enter,
        modifiers: Vt100Modifiers::default(),
    })
    .expect("send Enter");

    let exited = wait_for_pty_predicate(&pty, Duration::from_secs(8), |s| !s.process_alive)
        .expect("vim exited cleanly");
    assert_eq!(exited.exit_code, Some(0));
    assert!(!exited.alternate_screen);

    let saved = std::fs::read_to_string(&target_file).expect("read vim-saved file");
    assert_eq!(saved, "Hello from real VT100 Vim!\n");

    pty.shutdown();
    assert_eq!(registry.active_count(), 0);
}

#[cfg(unix)]
#[test]
fn real_python3_mid_command_input_prompt_and_interactive_bash_sigwinch_ctrl_c_work() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let registry = ProcessGroupRegistry::new();

    // 1. Mid-command `input("Handle> ")` without trailing newline renders immediately on the live grid.
    let py_cfg = InteractivePtyConfig::command(
        "/usr/bin/python3",
        vec![
            "-u".to_owned(),
            "-c".to_owned(),
            "ans = input('Handle> '); print('Reply=' + ans)".to_owned(),
        ],
        tmp.path(),
        80,
        24,
    );
    let py_pty = InteractivePtySession::spawn(py_cfg, registry.clone()).expect("spawn python3");
    let prompt_snap = wait_for_pty_predicate(&py_pty, Duration::from_secs(6), |s| {
        s.plain_text().contains("Handle>")
    })
    .expect("mid-command input() prompt rendered");
    assert!(prompt_snap.process_alive);

    py_pty
        .write_raw(b"ferris_live\r")
        .expect("reply to input()");
    let done_snap = wait_for_pty_predicate(&py_pty, Duration::from_secs(6), |s| {
        !s.process_alive && s.plain_text().contains("Reply=ferris_live")
    })
    .expect("python3 printed reply and exited");
    assert_eq!(done_snap.exit_code, Some(0));
    py_pty.shutdown();
    assert_eq!(registry.active_count(), 0);

    // 2. Interactive shell session (rc disabled for deterministic prompt/DSR on bash & zsh):
    //    live TIOCSWINSZ resize, DSR `\x1b[6n` roundtrip, and `Ctrl+C` foreground interrupt!
    let sh_cfg = InteractivePtyConfig::shell(tmp.path(), 80, 24).without_shell_rc();
    let sh_pty =
        InteractivePtySession::spawn(sh_cfg, registry.clone()).expect("spawn interactive shell");
    sh_pty.resize(132, 41).expect("TIOCSWINSZ resize to 132x41");
    sh_pty.write_raw(b"stty size\r").expect("query stty size");
    let resized_snap = wait_for_pty_predicate(&sh_pty, Duration::from_secs(6), |s| {
        s.plain_text().contains("41 132")
    })
    .expect("kernel PTY reported 41 rows x 132 cols");
    assert_eq!(resized_snap.cols, 132);
    assert_eq!(resized_snap.rows, 41);

    // Real DSR `\x1b[6n` query from child shell answered automatically by `live_pty` reader thread!
    // Uses `printf` + `read -rsd R` so both `bash` and `zsh` work (`zsh`'s `read -p` reads a coprocess).
    sh_pty
        .write_raw(
            b"printf '\\033[6n'; IFS=';' read -rsd R ROW COL && echo \"DSR_OK:${ROW#*[}:${COL}\"\r",
        )
        .expect("run DSR query in shell");
    let dsr_snap = wait_for_pty_predicate(&sh_pty, Duration::from_secs(6), |s| {
        s.plain_text().contains("DSR_OK:")
    })
    .expect("DSR cursor position reply received by shell");
    assert!(dsr_snap.process_alive);

    // Foreground `Ctrl+C` (`\x03`) interrupts `sleep 30` while keeping interactive `bash` alive!
    sh_pty
        .write_raw(b"sleep 30; echo AFTER_SLEEP_INT\r")
        .expect("start foreground sleep");
    std::thread::sleep(Duration::from_millis(180));
    sh_pty
        .dispatch_input(&Vt100InputEvent::Key {
            key: Vt100Key::Char("c".to_owned()),
            modifiers: Vt100Modifiers {
                shift: false,
                alt: false,
                ctrl: true,
            },
        })
        .expect("send Ctrl+C");
    sh_pty
        .write_raw(b"echo SHELL_STILL_ALIVE\r")
        .expect("verify shell survived Ctrl+C");
    let survived = wait_for_pty_predicate(&sh_pty, Duration::from_secs(6), |s| {
        s.plain_text().contains("SHELL_STILL_ALIVE")
    })
    .expect("interactive bash remained alive after Ctrl+C");
    assert!(survived.process_alive);

    sh_pty.shutdown();
    assert_eq!(registry.active_count(), 0);
}

#[test]
fn vt100_compacts_blank_rows_tracks_osc7_wide_cursor_and_drains_osc52_once() {
    let mut emu = Vt100Emulator::with_scrollback(40, 6, 50);

    // 1. Blank rows serialize as `[]`; partial rows trim trailing unstyled spaces; inverse bars keep full width.
    let rep = emu.process(
        b"hello\r\n\x1b[7mSTATUS_BAR                              \x1b[0m\r\n\xe4\xb8\xad\x1b[3;1H",
    );
    assert_eq!(rep.len(), 0);
    let snap = emu.snapshot();
    assert_eq!(snap.rows_data[0].len(), 1);
    assert_eq!(snap.rows_data[0][0].text, "hello");
    assert_eq!(snap.rows_data[0][0].cols, 5);
    assert_eq!(snap.rows_data[1].len(), 1);
    assert_eq!(snap.rows_data[1][0].cols, 40);
    assert!(
        snap.rows_data[3].is_empty(),
        "empty row must serialize as []"
    );
    // Cursor at `(2, 0)` rests on wide glyph `'中'` (`cursor_wide == true`).
    assert_eq!(snap.cursor_row, 2);
    assert_eq!(snap.cursor_col, 0);
    assert!(snap.cursor_wide);

    // 2. OSC 7 percent-decoded CWD + OSC 52 one-shot `take_snapshot` + duplicate copy `clipboard_seq`.
    let osc_rep = emu.process(
        b"\x1b]7;file://localhost/tmp/folder%20with%20spaces\x07\x1b]52;c;Y29weV9vbmU=\x07",
    );
    assert_eq!(osc_rep.len(), 0);
    let first_take = emu.take_snapshot();
    assert_eq!(first_take.cwd.as_deref(), Some("/tmp/folder with spaces"));
    assert_eq!(first_take.clipboard_seq, 1);
    assert_eq!(first_take.clipboard_osc52.as_deref(), Some("copy_one"));

    // Subsequent `take_snapshot` without a new OSC 52 carries `clipboard_osc52 == None` (zero wire bloat).
    let second_take = emu.take_snapshot();
    assert_eq!(second_take.clipboard_seq, 1);
    assert!(second_take.clipboard_osc52.is_none());

    // Copying the exact same payload again bumps `clipboard_seq` to 2 and emits it once more.
    let dup_rep = emu.process(b"\x1b]52;c;Y29weV9vbmU=\x07");
    assert_eq!(dup_rep.len(), 0);
    let third_take = emu.take_snapshot();
    assert_eq!(third_take.clipboard_seq, 2);
    assert_eq!(third_take.clipboard_osc52.as_deref(), Some("copy_one"));
}

#[cfg(unix)]
#[test]
fn live_pty_enforces_fd_cloexec_and_tracks_live_foreground_cwd() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sub_dir = tmp.path().join("nested_live_cwd");
    std::fs::create_dir_all(&sub_dir).expect("create sub_dir");
    let registry = ProcessGroupRegistry::new();

    // 1. Verify no PTY master, slave, or wakeup pipe descriptor (> 2) leaks across `execve`
    // relative to the test runner's own inherited file-descriptor baseline!
    let fd_probe_script = concat!(
        "import os; ",
        "fd_dir = '/proc/self/fd' if os.path.exists('/proc/self/fd') else '/dev/fd'; ",
        "fds = sorted(int(x) for x in os.listdir(fd_dir)); ",
        "pty_leaks = 0\n",
        "if fd_dir == '/proc/self/fd':\n",
        "    for x in fds:\n",
        "        if x > 2:\n",
        "            try:\n",
        "                tgt = os.readlink(f'{fd_dir}/{x}')\n",
        "                if '/ptmx' in tgt or '/pts/' in tgt:\n",
        "                    pty_leaks += 1\n",
        "            except OSError:\n",
        "                pass\n",
        "print(f'FDS={\", \".join(str(x) for x in fds if x <= 2).replace(\" \", \"\")} EXTRA={len([x for x in fds if x > 2])} PTY_LEAKS={pty_leaks}')"
    );
    let baseline_out = std::process::Command::new("/usr/bin/python3")
        .args(["-u", "-c", fd_probe_script])
        .current_dir(tmp.path())
        .output()
        .expect("baseline python3 fd probe");
    assert!(baseline_out.status.success(), "baseline probe failed");
    let baseline_stdout = String::from_utf8_lossy(&baseline_out.stdout);
    let baseline_extra_token = baseline_stdout
        .split_whitespace()
        .find(|tok| tok.starts_with("EXTRA="))
        .expect("baseline EXTRA= token");

    let fd_probe_cfg = InteractivePtyConfig::command(
        "/usr/bin/python3",
        vec!["-u".to_owned(), "-c".to_owned(), fd_probe_script.to_owned()],
        tmp.path(),
        120,
        24,
    );
    let fd_pty =
        InteractivePtySession::spawn(fd_probe_cfg, registry.clone()).expect("spawn fd probe");
    let fd_snap = wait_for_pty_predicate(&fd_pty, Duration::from_secs(6), |s| {
        !s.process_alive && s.plain_text().contains("PTY_LEAKS=")
    })
    .expect("fd probe finished");
    let pty_text = fd_snap.plain_text();
    assert!(
        pty_text.contains("FDS=0,1,2"),
        "expected stdio FDs 0,1,2 in PTY child: {pty_text}"
    );
    assert!(
        pty_text.contains("PTY_LEAKS=0"),
        "master/slave PTY descriptor leaked on fd > 2: {pty_text}"
    );
    assert!(
        pty_text.contains(baseline_extra_token),
        "wakeup pipe or PTY FD leaked relative to runner baseline ({baseline_extra_token}): {pty_text}"
    );
    fd_pty.shutdown();

    // 2. Verify `cd nested_live_cwd` inside an interactive shell updates `snap.cwd` dynamically!
    let sh_cfg = InteractivePtyConfig::shell(tmp.path(), 80, 24).without_shell_rc();
    let sh_pty = InteractivePtySession::spawn(sh_cfg, registry.clone()).expect("spawn shell");
    sh_pty
        .write_raw(b"cd nested_live_cwd && echo CWD_CHANGED_OK\r")
        .expect("cd into nested_live_cwd");
    let moved_snap = wait_for_pty_predicate(&sh_pty, Duration::from_secs(6), |s| {
        s.plain_text().contains("CWD_CHANGED_OK")
            && s.cwd
                .as_deref()
                .is_some_and(|c| c.ends_with("nested_live_cwd"))
    })
    .expect("live PTY snapshot reflected updated foreground cwd");
    assert!(
        moved_snap
            .cwd
            .as_deref()
            .is_some_and(|c| c.ends_with("nested_live_cwd"))
    );
    sh_pty.shutdown();
    assert_eq!(registry.active_count(), 0);
}
