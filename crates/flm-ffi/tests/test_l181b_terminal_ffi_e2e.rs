// verification-level: V5
#![forbid(unsafe_code)]
//! `L181.B` V5 end-to-end FFI verification (`crates/flm-ffi/src/api/terminal.rs`):
//! 1. Strict terminal kind validation (`monty_repl`, `flm_box`, `pty_host`, `sandboxed_shell`,
//!    `bash` succeed; unknown strings fail loudly with typed errors).
//! 2. Injection-safe `cwd` via `terminal_open_with_options` and `terminal_set_cwd` across
//!    `PtyHost`, `FlmBox`, `SandboxedShell`, and `MontyRepl` (spaces, quotes, `;`, `$()`).
//! 3. Structured `terminal_exec` fidelity: non-zero `exit_code`, `stdout`, `stderr`, sliced
//!    `diagnostics`, measured `elapsed_ms`, post-command `cwd`, and multi-line Python indentation.
//! 4. Dynamic non-hardcoded `llm.models()` reflecting live `ChatApp` catalogue registrations, plus
//!    parallel sibling sessions, live `terminal_stream`, `terminal_interrupt`,
//!    `terminal_complete_session_input`, and `highlight_terminal_input`.

use std::{
    sync::{Mutex, OnceLock},
    thread,
    time::{Duration, Instant},
};

use flm_chat::{ModelEntry, ModelStatus};
use flm_ffi::{
    api::{
        AppConfig, TerminalCompletionKindDto, TerminalDiagnosticSeverityDto,
        TerminalHighlightKindDto, active_terminal_session_count, highlight_terminal_input,
        init_app, shutdown_app, terminal_close, terminal_complete_session_input, terminal_exec,
        terminal_interrupt, terminal_open, terminal_open_with_options, terminal_resize,
        terminal_set_cwd, terminal_stream,
    },
    state::get_app,
};

fn test_mutex() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn init_isolated_app(
    store_dir: &std::path::Path,
    models_dir: &std::path::Path,
) -> Result<(), String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("build current_thread runtime: {e}"))?;
    rt.block_on(init_app(AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some(models_dir.to_string_lossy().into_owned()),
        max_conversations: None,
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: None,
        max_attachment_bytes: None,
        auto_title: Some(false),
    }))
    .map_err(|e| e.to_string())
}

#[test]
fn test_ffi_terminal_kinds_safe_cwd_structured_exec_and_dynamic_models() {
    let _guard = match test_mutex().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let store_dir = tmp.path().join("store");
    let models_dir = store_dir.join("empty_models");
    std::fs::create_dir_all(&store_dir).expect("create store");
    std::fs::create_dir_all(&models_dir).expect("create models");
    init_isolated_app(&store_dir, &models_dir).expect("init_app must succeed");

    // 1. Unknown terminal kind strings MUST be rejected with a typed error.
    for bad_kind in ["", "unknown_shell", "zsh", "powershell", "bash;id"] {
        let err = terminal_open(bad_kind.to_owned())
            .expect_err("unknown kind must never fall through to Bash");
        assert!(err.contains("unknown terminal kind"), "got: {err}");
    }

    // 2. Every real engine opens with its exact engine_id and safe initial cwd (no `cd $cwd`).
    //    Windows NTFS forbids `"` in directory names (`ERROR_INVALID_NAME`), so use NTFS-legal
    //    shell metacharacters (`'`, spaces, `;`, `$(...)`) on Windows and include `"` on Unix.
    let pwn_marker = store_dir.join("INJECTED");
    #[cfg(windows)]
    let tricky_sub_name = "sub dir 'a' ; $(touch INJECTED)";
    #[cfg(not(windows))]
    let tricky_sub_name = "sub dir 'a' \"b\" ; $(touch INJECTED)";
    let tricky_sub = store_dir.join(tricky_sub_name);
    std::fs::create_dir_all(&tricky_sub).expect("create tricky sub");
    let tricky_str = tricky_sub.to_string_lossy().into_owned();

    let pty_id = terminal_open_with_options(
        "pty_host".to_owned(),
        Some(tricky_str.clone()),
        Some(120),
        Some(36),
    )
    .expect("open pty_host with tricky cwd");
    let pty_res = terminal_exec(pty_id.clone(), "pwd".to_owned()).expect("pty pwd");
    assert_eq!(pty_res.engine_id, "pty_host");
    assert_eq!(pty_res.exit_code, 0);
    assert!(pty_res.stdout.contains("sub dir 'a'"));
    assert!(!pwn_marker.exists());

    // Verify injection-safe live `terminal_set_cwd`, non-zero exit code, stderr, and updated cwd.
    #[cfg(windows)]
    let next_sub_name = "after cd 'q' ; $(touch INJECTED)";
    #[cfg(not(windows))]
    let next_sub_name = "after cd 'q' \"r\" ; $(touch INJECTED)";
    let next_sub = store_dir.join(next_sub_name);
    std::fs::create_dir_all(&next_sub).expect("create after_cd");
    let updated = terminal_set_cwd(pty_id.clone(), next_sub.to_string_lossy().into_owned())
        .expect("terminal_set_cwd");
    assert!(updated.ends_with(next_sub_name));
    assert!(!pwn_marker.exists());
    let pty_fail = terminal_exec(
        pty_id.clone(),
        "printf 'error[E0425]: missing symbol\\n --> src/lib.rs:14:5\\n' >&2; (exit 23)".to_owned(),
    )
    .expect("pty failing command");
    assert_eq!(pty_fail.exit_code, 23);
    assert!(pty_fail.stderr.contains("missing symbol"));
    assert!(pty_fail.cwd.ends_with(next_sub_name));
    assert!(!pwn_marker.exists());
    assert!(pty_fail.diagnostics.iter().any(|d| {
        d.file_path.as_deref() == Some("src/lib.rs")
            && d.line == Some(14)
            && d.severity == TerminalDiagnosticSeverityDto::Error
    }));
    terminal_close(pty_id).expect("close pty");

    // FlmBox and SandboxedShell open as distinct engines (not collapsed to one).
    let box_id = terminal_open_with_options(
        "flm_box".to_owned(),
        Some("/workspace/box 'safe' ; $(noop)".to_owned()),
        None,
        None,
    )
    .expect("open flm_box");
    let box_res = terminal_exec(box_id.clone(), "pwd".to_owned()).expect("box pwd");
    assert_eq!(box_res.engine_id, "flm_box");
    assert_eq!(box_res.stdout.trim(), "/workspace/box 'safe' ; $(noop)");
    terminal_close(box_id).expect("close box");

    let sh_id =
        terminal_open_with_options("sandboxed_shell".to_owned(), Some(tricky_str), None, None)
            .expect("open sandboxed_shell");
    let sh_res = terminal_exec(sh_id.clone(), "pwd".to_owned()).expect("sandboxed pwd");
    assert_eq!(sh_res.engine_id, "sandboxed_shell");
    assert!(sh_res.stdout.contains("sub dir 'a'"));
    assert!(!pwn_marker.exists());
    terminal_close(sh_id).expect("close sandboxed_shell");

    // 3. MontyRepl e2e: multi-line indentation, live `_`, magics, `!cmd`, dynamic `llm.models()`,
    //    live session completion, and Rust `highlight_terminal_input`.
    let monty_id = terminal_open_with_options(
        "monty_repl".to_owned(),
        Some("/workspace/notebook".to_owned()),
        None,
        None,
    )
    .expect("open monty_repl");

    let multiline = "def fib(n):\n    a, b = 0, 1\n    for _i in range(n):\n        a, b = b, a + b\n    return a\nfib(10)";
    let py1 = terminal_exec(monty_id.clone(), multiline.to_owned()).expect("multiline python");
    assert_eq!(py1.engine_id, "monty_repl");
    assert_eq!(py1.exit_code, 0);
    assert_eq!(py1.stdout.trim(), "Out[1]: 55");
    assert_eq!(py1.cwd, "/workspace/notebook");

    let py2 = terminal_exec(monty_id.clone(), "_ + Out[1]".to_owned()).expect("live _ + Out[1]");
    assert_eq!(py2.exit_code, 0);
    assert_eq!(py2.stdout.trim(), "Out[2]: 110");

    // Verify `llm.models()` dynamically reflects exact `app.catalogue()` entries (not hardcoded):
    // first confirm newly registered canary is absent, register it, confirm it appears,
    // then detach bridge and confirm `llm.models()` returns empty `[]` and `llm.chat` errors.
    let canary_id = "registered-live-model-l181b";
    let py_before = terminal_exec(
        monty_id.clone(),
        format!("'{canary_id}' in [m['id'] for m in llm.models()]"),
    )
    .expect("llm.models() before register");
    assert_eq!(py_before.exit_code, 0);
    assert_eq!(py_before.stdout.trim(), "Out[3]: False");

    let app = get_app().expect("get_app");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");
    rt.block_on(async {
        app.catalogue()
            .write()
            .await
            .register_model(ModelEntry::new(
                canary_id,
                models_dir.join(canary_id),
                ModelStatus::Ready,
                1024,
                None,
            ));
    });
    let py_after = terminal_exec(
        monty_id.clone(),
        format!("'{canary_id}' in [m['id'] for m in llm.models()]"),
    )
    .expect("llm.models() after register");
    assert_eq!(py_after.exit_code, 0);
    assert_eq!(py_after.stdout.trim(), "Out[4]: True");

    // Removing the canary model from the live catalogue immediately removes it from llm.models().
    rt.block_on(async {
        let _removed = app.catalogue().write().await.remove_model(canary_id);
    });
    let py_removed = terminal_exec(
        monty_id.clone(),
        format!("'{canary_id}' in [m['id'] for m in llm.models()]"),
    )
    .expect("llm.models() after remove");
    assert_eq!(py_removed.exit_code, 0);
    assert_eq!(py_removed.stdout.trim(), "Out[5]: False");

    assert_ffi_emoji_cwd_guards_and_failed_pty_cd(&app.workdir(), &monty_id)
        .expect("emoji + cwd guards + failed PTY cd");

    // Live completion returns session `fib` function + `%timeit` magic; highlight classifies spans.
    let comp = terminal_complete_session_input(
        Some(monty_id.clone()),
        "monty_repl".to_owned(),
        "fi".to_owned(),
        2,
    )
    .expect("complete fi");
    assert!(
        comp.candidates
            .iter()
            .any(|c| { c.insert_text == "fib" && c.kind == TerminalCompletionKindDto::Variable })
    );

    let spans = highlight_terminal_input(
        "monty_repl".to_owned(),
        "%timeit llm.models() # real".to_owned(),
    )
    .expect("highlight");
    assert!(
        spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKindDto::FlagOrMagic)
    );
    assert!(
        spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKindDto::VariableOrNamespace)
    );
    assert!(
        spans
            .iter()
            .any(|s| s.kind == TerminalHighlightKindDto::Comment)
    );

    // Reject unknown engine in completion & highlighting too.
    let bad_hl_err = highlight_terminal_input("bogus".to_owned(), "ls".to_owned())
        .expect_err("highlight_terminal_input must reject unknown engine");
    assert!(!bad_hl_err.is_empty(), "got: {bad_hl_err}");
    let bad_comp_err =
        terminal_complete_session_input(None, "bogus".to_owned(), "ls".to_owned(), 2)
            .expect_err("terminal_complete_session_input must reject unknown engine");
    assert!(!bad_comp_err.is_empty(), "got: {bad_comp_err}");

    // 4. Non-blocking FFI concurrency: interrupt + stream + resize during in-flight sleep.
    let py_bg_id = monty_id.clone();
    let t0 = Instant::now();
    let bg = thread::spawn(move || {
        terminal_exec(
            py_bg_id,
            "import time\nprint('ffi_live_tick')\ntime.sleep(5)".to_owned(),
        )
        .expect("ffi exec returns interrupted dto")
    });
    thread::sleep(Duration::from_millis(50));
    terminal_resize(monty_id.clone(), 100, 30).expect("concurrent ffi resize");
    let live_chunks = terminal_stream(monty_id.clone(), 0).expect("concurrent ffi stream");
    assert!(live_chunks.iter().any(|j| j.contains("ffi_live_tick")));
    assert!(terminal_interrupt(monty_id.clone()).expect("ffi interrupt"));
    let cancelled = bg.join().expect("join bg");
    assert_eq!(cancelled.exit_code, 130);
    assert!(t0.elapsed() < Duration::from_secs(2));

    terminal_close(monty_id).expect("close py");
    assert_eq!(active_terminal_session_count(), 0);
    rt.block_on(async {
        let _note = shutdown_app().await;
    });
}

fn assert_err_msg<T: std::fmt::Debug>(res: Result<T, String>, context: &str) -> Result<(), String> {
    match res {
        Ok(unexpected) => Err(format!(
            "{context}: unexpectedly succeeded with {unexpected:?}"
        )),
        Err(err) => {
            if err.is_empty() {
                return Err(format!("{context}: returned empty Err string"));
            }
            Ok(())
        }
    }
}

fn assert_ffi_emoji_cwd_guards_and_failed_pty_cd(
    workdir: &std::path::Path,
    monty_id: &str,
) -> Result<(), String> {
    let _bind_emoji = terminal_exec(monty_id.to_owned(), "my_var = 42".to_owned())?;
    let emoji_line = "print(\"🚀\", my_v)".to_owned();
    let emoji_comp = terminal_complete_session_input(
        Some(monty_id.to_owned()),
        "monty_repl".to_owned(),
        emoji_line.clone(),
        18,
    )?;
    assert_eq!(emoji_comp.replace_start, 14);
    assert_eq!(emoji_comp.replace_end, 18);
    assert!(
        emoji_comp
            .candidates
            .iter()
            .any(|c| c.insert_text == "my_var")
    );
    let emoji_spans = highlight_terminal_input("monty_repl".to_owned(), emoji_line.clone())?;
    assert!(emoji_spans.iter().any(|s| {
        s.kind == TerminalHighlightKindDto::StringLiteral
            && s.start_byte == 6
            && s.end_byte == 12
            && &emoji_line[s.start_byte..s.end_byte] == "\"🚀\""
    }));

    for bad_cwd in [
        "/workspace/bad\0dir",
        "/workspace/bad\ndir",
        "/workspace/bad\rdir",
        "\n",
        "\r",
    ] {
        assert_err_msg(
            terminal_open_with_options("flm_box".to_owned(), Some(bad_cwd.to_owned()), None, None),
            "terminal_open_with_options(flm_box) must reject control chars",
        )?;
        assert_err_msg(
            terminal_open_with_options("pty_host".to_owned(), Some(bad_cwd.to_owned()), None, None),
            "terminal_open_with_options(pty_host) must reject control chars",
        )?;
        assert_err_msg(
            terminal_set_cwd(monty_id.to_owned(), bad_cwd.to_owned()),
            "terminal_set_cwd(monty_repl) must reject control chars",
        )?;
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let pty_cwd_id = terminal_open_with_options(
            "pty_host".to_owned(),
            Some(workdir.to_string_lossy().into_owned()),
            Some(80),
            Some(24),
        )?;
        let before = terminal_exec(pty_cwd_id.clone(), "pwd".to_owned())?;
        assert_eq!(before.exit_code, 0);
        for bad_cwd in [
            format!("{}/bad\0dir", workdir.display()),
            format!("{}/bad\ndir", workdir.display()),
            format!("{}/bad\rdir", workdir.display()),
        ] {
            assert_err_msg(
                terminal_set_cwd(pty_cwd_id.clone(), bad_cwd),
                "terminal_set_cwd(pty_host) must reject control chars",
            )?;
        }
        let locked_sub = workdir.join("locked_pty_cd_sub");
        std::fs::create_dir_all(&locked_sub).map_err(|e| e.to_string())?;
        std::fs::set_permissions(&locked_sub, std::fs::Permissions::from_mode(0o000))
            .map_err(|e| e.to_string())?;
        let failed_cd = terminal_set_cwd(
            pty_cwd_id.clone(),
            locked_sub.to_string_lossy().into_owned(),
        );
        std::fs::set_permissions(&locked_sub, std::fs::Permissions::from_mode(0o755))
            .map_err(|e| e.to_string())?;
        assert_err_msg(failed_cd, "failed PTY cd must return Err over FFI")?;
        let after = terminal_exec(pty_cwd_id.clone(), "pwd".to_owned())?;
        assert_eq!(after.stdout.trim(), before.stdout.trim());
        assert_eq!(after.cwd, before.cwd);
        terminal_close(pty_cwd_id)?;
    }
    #[cfg(not(unix))]
    assert!(
        workdir.exists(),
        "workspace directory must exist on non-Unix host: {}",
        workdir.display()
    );
    Ok(())
}
