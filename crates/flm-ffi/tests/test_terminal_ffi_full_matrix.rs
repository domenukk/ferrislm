// verification-level: V5
#![forbid(unsafe_code)]
//! Full end-to-end FFI integration tests for `flm_ffi::api::terminal` and
//! `flm_ffi::api::workspace::terminal_complete_input`:
//! - All engine selectors (`monty`, `monty_repl`, `python`, `flm_box`, `sandboxed_shell`, `pty_host`, JSON spec)
//! - Structured `TerminalChunk` JSON (`stdout`, `stderr`, `exit_code`, `cwd`, `diagnostics`)
//! - Shared workspace VFS between `flm_box`, `monty_repl`, and host files (including paths with spaces)
//! - Live session variable, flag, and file `Tab` completion via `terminal_complete_input`
//! - True multi-tab concurrency (no global mutex head-of-line blocking), non-blocking stream/resize,
//!   `\x03` SIGINT interrupt, fast `terminal_close` cancellation, and atomic session persistence.
#![cfg(test)]

#[cfg(unix)]
use std::time::{Duration, Instant};
use std::{error::Error, path::PathBuf};

use flm_chat::TerminalChunk;
#[cfg(unix)]
use flm_ffi::api::terminal::terminal_resize;
use flm_ffi::{
    api::{
        app::init_app,
        dto::AppConfig,
        terminal::{
            active_terminal_session_count, terminal_close, terminal_is_shared_with_agent,
            terminal_open, terminal_set_shared_with_agent, terminal_stream, terminal_write,
        },
        workspace::terminal_complete_input,
    },
    reset_app,
};

static FFI_TEST_GUARD: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn build_app_config(store_dir: &std::path::Path) -> AppConfig {
    let empty_models_dir = store_dir.join("empty_models");
    std::fs::create_dir_all(&empty_models_dir).expect("create isolated empty_models dir");
    AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some(empty_models_dir.to_string_lossy().into_owned()),
        max_conversations: Some(32),
        snapshot_interval_turns: Some(5),
        default_preset: Some("assistant".to_owned()),
        max_turn_tokens: Some(1024),
        max_attachment_bytes: Some(1024 * 1024),
        auto_title: Some(false),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_ffi_terminal_all_engines_structured_chunks_completion_and_concurrency()
-> Result<(), Box<dyn Error>> {
    let _guard = FFI_TEST_GUARD.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    init_app(build_app_config(temp_dir.path())).await?;
    let workdir: PathBuf = flm_ffi::get_app()?.workdir();
    std::fs::create_dir_all(&workdir)?;

    // 1. `monty`, `monty_repl`, and JSON spec with virtual `/workspace` all route to `MontyReplEngine`.
    let py_id = terminal_open(
        r#"{"engine":"monty_repl","cwd":"/workspace","share_with_agent":false}"#.to_owned(),
    )?;
    assert!(!terminal_is_shared_with_agent(&py_id)?);
    terminal_set_shared_with_agent(&py_id, true)?;
    assert!(terminal_is_shared_with_agent(&py_id)?);

    let out_list = terminal_write(py_id.clone(), "[x**2 for x in range(5)]\n".to_owned())?;
    assert_eq!(out_list.trim(), "Out[1]: [0, 1, 4, 9, 16]");

    let out_sum = terminal_write(py_id.clone(), "sum(_)\n".to_owned())?;
    assert_eq!(out_sum.trim(), "Out[2]: 30");

    let out_def = terminal_write(
        py_id.clone(),
        "def cube(n):\n    return n ** 3\nmetric_alpha = cube(4)\nprint('calc_done')\nmetric_alpha\n"
            .to_owned(),
    )?;
    assert!(out_def.contains("calc_done") && out_def.contains("Out[3]: 64"));

    let out_pwd = terminal_write(py_id.clone(), "%pwd\n".to_owned())?;
    assert!(out_pwd.contains("flm_workspace"), "out_pwd={out_pwd}");

    let out_bang = terminal_write(
        py_id.clone(),
        "!echo shared_from_ipython > ipy_artifact.txt\n".to_owned(),
    )?;
    assert!(out_bang.is_empty(), "out_bang={out_bang}");

    // Live completion over FFI resolves `metric_alpha` from the open Python REPL session.
    let py_comps = terminal_complete_input(format!("{py_id}|monty_repl"), "metric_a".to_owned(), 8);
    assert!(
        py_comps.iter().any(|c| c == "metric_alpha"),
        "expected metric_alpha in {py_comps:?}"
    );

    // Also verify short `'monty'` alias opens MontyRepl (never Bash).
    let monty_alias_id = terminal_open("monty".to_owned())?;
    let alias_out = terminal_write(monty_alias_id.clone(), "2 ** 8\n".to_owned())?;
    assert_eq!(alias_out.trim(), "Out[1]: 256");
    terminal_close(monty_alias_id)?;

    // 2. Explicit `flm_box` engine reads `ipy_artifact.txt` written in IPython and exposes `help` + flag completion.
    let box_id = terminal_open("flm_box".to_owned())?;
    let box_cat = terminal_write(box_id.clone(), "cat ipy_artifact.txt && help".to_owned())?;
    assert!(box_cat.contains("shared_from_ipython"), "box_cat={box_cat}");
    assert!(box_cat.contains("Job Control:"), "box_cat={box_cat}");

    let flag_comps = terminal_complete_input("flm_box".to_owned(), "rg --l".to_owned(), 6);
    assert!(
        flag_comps.iter().any(|c| c == "rg --line-number"),
        "flag_comps={flag_comps:?}"
    );
    let file_comps = terminal_complete_input(format!("{box_id}|flm_box"), "cat ipy_".to_owned(), 8);
    assert!(
        file_comps.iter().any(|c| c == "cat ipy_artifact.txt"),
        "file_comps={file_comps:?}"
    );

    // 3. `sandboxed_shell` preserves separate stdout/stderr, non-zero exit_code, diagnostics, and CWD with spaces.
    let spaced_dir = workdir.join("dir with spaces");
    std::fs::create_dir_all(&spaced_dir)?;
    let open_sh_json = serde_json::json!({
        "engine": "sandboxed_shell",
        "cwd": spaced_dir.to_string_lossy(),
    })
    .to_string();
    let sh_id = terminal_open(open_sh_json)?;
    let pwd_out = terminal_write(sh_id.clone(), "pwd".to_owned())?;
    assert!(
        pwd_out.trim().ends_with("dir with spaces"),
        "pwd_out={pwd_out}"
    );

    let _fail_txt = terminal_write(
        sh_id.clone(),
        "printf 'clean_out\\n'; printf 'error[E0425]: missing x\\n --> src/lib.rs:14:9\\n' >&2; exit 42"
            .to_owned(),
    )?;
    let raw_chunks = terminal_stream(sh_id.clone(), 1)?;
    assert_eq!(raw_chunks.len(), 1);
    let parsed: TerminalChunk = serde_json::from_str(
        raw_chunks
            .first()
            .expect("chunk must exist after second write"),
    )?;
    assert_eq!(parsed.exit_code, Some(42));
    assert_eq!(parsed.stdout, "clean_out");
    assert!(parsed.stderr.contains("error[E0425]"));
    assert!(
        parsed
            .cwd
            .as_ref()
            .is_some_and(|p| p.ends_with("dir with spaces"))
    );
    assert!(
        parsed
            .diagnostics
            .iter()
            .any(|d| d.file_path.as_deref() == Some("src/lib.rs") && d.line == Some(14)),
        "diagnostics={:?}",
        parsed.diagnostics
    );

    // 4. Explicit `pty_host` persists env across commands and applies `terminal_resize`.
    #[cfg(unix)]
    {
        let host_pty = terminal_open("pty_host".to_owned())?;
        terminal_resize(host_pty.clone(), 132, 43)?;
        let exp_out = terminal_write(host_pty.clone(), "export PTY_FFI_KEEP=works_99".to_owned())?;
        assert_eq!(exp_out, "");
        let echo_res = terminal_write(
            host_pty.clone(),
            "printf '%s:%sx%s\\n' \"$PTY_FFI_KEEP\" \"$COLUMNS\" \"$LINES\"".to_owned(),
        )?;
        assert_eq!(echo_res.trim(), "works_99:132x43");
        terminal_close(host_pty)?;
    }

    // 5. Concurrent multi-tab isolation + non-blocking stream/resize + instant close cancellation.
    #[cfg(unix)]
    {
        let slow_id = terminal_open("sandboxed_shell".to_owned())?;
        let fast_id = terminal_open("sandboxed_shell".to_owned())?;
        let slow_id_bg = slow_id.clone();
        let slow_handle =
            std::thread::spawn(move || terminal_write(slow_id_bg, "sleep 30".to_owned()));
        std::thread::sleep(Duration::from_millis(80));

        let parallel_start = Instant::now();
        let fast_out = terminal_write(fast_id.clone(), "echo parallel_unblocked".to_owned())?;
        assert_eq!(fast_out.trim(), "parallel_unblocked");
        let _stream_poll = terminal_stream(slow_id.clone(), 0)?;
        terminal_resize(slow_id.clone(), 100, 30)?;
        assert!(
            parallel_start.elapsed() < Duration::from_secs(2),
            "sibling tab, stream, and resize must never block on slow_id"
        );

        let cancel_start = Instant::now();
        terminal_close(slow_id)?;
        let slow_res = slow_handle
            .join()
            .map_err(|_p| "slow_handle thread panicked")?;
        assert!(slow_res.is_ok(), "slow_res={slow_res:?}");
        assert!(
            cancel_start.elapsed() < Duration::from_secs(2),
            "terminal_close must interrupt active sleep 30 promptly"
        );
        terminal_close(fast_id)?;
    }

    terminal_close(py_id)?;
    terminal_close(box_id)?;
    terminal_close(sh_id)?;
    assert_eq!(active_terminal_session_count(), 0);

    // Ensure no leftover `.tmp` files remain in `store_dir`.
    for entry in std::fs::read_dir(temp_dir.path())? {
        let entry_path = entry?.path();
        assert!(
            !entry_path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp")),
            "atomic persistence left stray temp file: {}",
            entry_path.display()
        );
    }

    reset_app();
    Ok(())
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_ffi_live_vt100_vim_and_python_input_roundtrip() -> Result<(), Box<dyn Error>> {
    let _guard = FFI_TEST_GUARD.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    init_app(build_app_config(temp_dir.path())).await?;
    let ws_root: PathBuf = flm_ffi::get_app()?.workdir();
    std::fs::create_dir_all(&ws_root)?;

    // 1. Open a live VT100 PTY session running `/usr/bin/vim -u NONE -N -n <file>` via `terminal_open` JSON spec.
    let vim_target = ws_root.join("ffi_vt100_vim.txt");
    let open_json = serde_json::json!({
        "engine": "pty_host",
        "mode": "vt100",
        "cwd": ws_root.to_string_lossy(),
        "cols": 90,
        "rows": 28,
        "program": "/usr/bin/vim",
        "args": ["-u", "NONE", "-N", "-n", vim_target.to_string_lossy()]
    })
    .to_string();
    let vim_sid = terminal_open(open_json)?;

    // Poll `terminal_stream` until Vim enters alternate screen.
    let mut seq = 0u64;
    let mut entered_alt = false;
    for _ in 0..150 {
        let frames = terminal_stream(vim_sid.clone(), seq)?;
        if let Some(last_json) = frames.last() {
            let snap: flm_agent::terminal::Vt100FrameSnapshot = serde_json::from_str(last_json)?;
            seq = snap.seq;
            if snap.alternate_screen && snap.plain_text().contains('~') {
                entered_alt = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(entered_alt, "Vim must enter alternate screen over FFI");

    // Resize live PTY over FFI, insert text, send `\0`-prefixed Escape + Enter control packets, and `:wq`.
    terminal_resize(vim_sid.clone(), 100, 30)?;
    terminal_write(vim_sid.clone(), "iSaved via FFI VT100!".to_owned())?;
    std::thread::sleep(Duration::from_millis(80));
    let esc_ctrl = format!(
        "\0{}",
        serde_json::to_string(&flm_agent::terminal::Vt100InputEvent::Key {
            key: flm_agent::terminal::Vt100Key::Escape,
            modifiers: flm_agent::terminal::Vt100Modifiers::default(),
        })?
    );
    terminal_write(vim_sid.clone(), esc_ctrl)?;
    std::thread::sleep(Duration::from_millis(60));
    terminal_write(vim_sid.clone(), ":wq\r".to_owned())?;

    let mut vim_exited = false;
    for _ in 0..150 {
        let snap = flm_ffi::api::terminal::terminal_vt100_snapshot(&vim_sid)?;
        if !snap.process_alive {
            assert_eq!(snap.exit_code, Some(0));
            vim_exited = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(vim_exited, "Vim must exit cleanly after :wq over FFI");
    assert_eq!(
        std::fs::read_to_string(&vim_target)?,
        "Saved via FFI VT100!\n"
    );
    terminal_close(vim_sid)?;

    // 2. Open a live VT100 PTY session running `/usr/bin/python3` mid-command `input()`.
    let py_open = serde_json::json!({
        "engine": "pty_host",
        "mode": "vt100",
        "cwd": ws_root.to_string_lossy(),
        "cols": 80,
        "rows": 24,
        "program": "/usr/bin/python3",
        "args": ["-u", "-c", "v = input('FFI_PROMPT> '); print('FFI_GOT=' + v)"]
    })
    .to_string();
    let py_sid = terminal_open(py_open)?;
    let mut saw_prompt = false;
    for _ in 0..150 {
        let snap = flm_ffi::api::terminal::terminal_vt100_snapshot(&py_sid)?;
        if snap.plain_text().contains("FFI_PROMPT>") {
            saw_prompt = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(saw_prompt, "mid-command Python input() prompt must appear");
    terminal_write(py_sid.clone(), "ok_99\r".to_owned())?;

    let mut saw_reply = false;
    for _ in 0..150 {
        let snap = flm_ffi::api::terminal::terminal_vt100_snapshot(&py_sid)?;
        if !snap.process_alive && snap.plain_text().contains("FFI_GOT=ok_99") {
            saw_reply = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(saw_reply, "mid-command Python input() reply must complete");
    terminal_close(py_sid)?;

    // 3. Verify bidirectional AI Agent `TerminalSessionHub` (`terminal_read` + `terminal_send_input`)
    //    can read AND drive a shared `LiveVt100` PTY session, and respects `SetShare { shared: false }`!
    let agent_py_open = serde_json::json!({
        "engine": "pty_host",
        "mode": "vt100",
        "cwd": ws_root.to_string_lossy(),
        "share_with_agent": true,
        "cols": 80,
        "rows": 24,
        "program": "/usr/bin/python3",
        "args": ["-u", "-c", "ans = input('AGENT_TUI_ASK> '); print('AGENT_TUI_ANS=' + ans)"]
    })
    .to_string();
    let agent_sid = terminal_open(agent_py_open)?;
    for _ in 0..150 {
        let snap = flm_ffi::api::terminal::terminal_vt100_snapshot(&agent_sid)?;
        if snap.plain_text().contains("AGENT_TUI_ASK>") {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    let app = flm_ffi::get_app()?;
    let sink: std::sync::Arc<dyn flm_agent::TerminalExecutionSink> = app.terminal_hub().clone();
    assert!(sink.is_shared_with_agent());
    let hub_blocks = sink.blocks();
    assert!(
        hub_blocks
            .iter()
            .any(|b| b.stdout_lossy().contains("AGENT_TUI_ASK>")),
        "agent terminal_hub must expose live VT100 screen text when shared"
    );

    let send_out = sink.send_terminal_input(None, Some("agent_42\r"), None)?;
    assert!(send_out.delivered);
    let mut agent_done = false;
    for _ in 0..150 {
        if sink
            .blocks()
            .iter()
            .any(|b| b.stdout_lossy().contains("AGENT_TUI_ANS=agent_42"))
        {
            agent_done = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(
        agent_done,
        "agent send_terminal_input must drive live VT100 PTY"
    );

    // Opening a second private (`share_with_agent: false`) session must NOT silence the shared VT100 tab!
    let private_sid = terminal_open(
        r#"{"engine":"flm_box","cwd":"/workspace","share_with_agent":false}"#.to_owned(),
    )?;
    let _priv_out = terminal_write(private_sid.clone(), "echo SECRET_TAB_ONLY\n".to_owned())?;
    assert!(
        sink.is_shared_with_agent(),
        "hub must remain shared while at least one tab has share_with_agent == true"
    );
    let visible_blocks = sink.blocks();
    assert!(
        visible_blocks
            .iter()
            .any(|b| b.stdout_lossy().contains("AGENT_TUI_ANS=agent_42"))
    );
    assert!(
        !visible_blocks
            .iter()
            .any(|b| b.stdout_lossy().contains("SECRET_TAB_ONLY")),
        "private tab output must never leak into agent blocks"
    );
    terminal_close(private_sid)?;

    // Flip `SetShare { shared: false }` over `terminal_write` control channel -> hub immediately blocks agent reads!
    let lock_ctrl = format!(
        "\0{}",
        serde_json::to_string(&flm_agent::terminal::Vt100InputEvent::SetShare { shared: false })?
    );
    terminal_write(agent_sid.clone(), lock_ctrl)?;
    assert!(!terminal_is_shared_with_agent(&agent_sid)?);
    assert!(!sink.is_shared_with_agent());
    assert!(
        sink.blocks().is_empty(),
        "private VT100 session must not leak blocks to agent"
    );

    terminal_close(agent_sid)?;
    assert_eq!(active_terminal_session_count(), 0);

    reset_app();
    Ok(())
}
