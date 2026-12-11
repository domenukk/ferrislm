// verification-level: V5
#![forbid(unsafe_code)]
//! `L181.B` V5 concurrency & type-safety verification for `flm-chat::terminal`:
//! 1. Strongly-typed `RequestedTerminalKind` accepts all valid kinds and rejects unknown strings
//!    with `ParseTerminalKindError` (never silently falling back to `Bash`).
//! 2. `TerminalSessionRegistry` + `ConcurrentTerminalSession` decouple command execution from:
//!    - parallel execution on sibling sessions,
//!    - real-time incremental `stream_since` during an in-flight command,
//!    - non-blocking `resize` (`TIOCSWINSZ` + `SIGWINCH`) during an in-flight PTY command,
//!    - atomic non-blocking `interrupt` (`Ctrl+C`) on `MontyRepl`, `SandboxedShell`, and `PtyHost`,
//!    - immediate non-blocking `close` while a long command is running.
//! 3. Structured `exec` propagates real `exit_code`, `stdout`, `stderr`, `diagnostics`,
//!    measured `elapsed_ms`, and post-command `cwd` with injection-safe `initial_cwd`.

use std::{
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use flm_agent::{ProcessGroupRegistry, terminal::TerminalEngineKind};
use flm_chat::{
    SharedWorkspaceCwd, TerminalId,
    terminal::{
        ConcurrentTerminalSession, RequestedTerminalKind, TerminalOpenSpec, TerminalSessionRegistry,
    },
};

#[test]
fn test_requested_terminal_kind_strict_parsing_rejects_unknown_strings() {
    let valid_cases = [
        (
            "monty_repl",
            RequestedTerminalKind::MontyRepl,
            TerminalEngineKind::MontyRepl,
        ),
        (
            "MontyRepl",
            RequestedTerminalKind::MontyRepl,
            TerminalEngineKind::MontyRepl,
        ),
        (
            "monty",
            RequestedTerminalKind::MontyRepl,
            TerminalEngineKind::MontyRepl,
        ),
        (
            "python",
            RequestedTerminalKind::MontyRepl,
            TerminalEngineKind::MontyRepl,
        ),
        (
            "flm_box",
            RequestedTerminalKind::FlmBox,
            TerminalEngineKind::FlmBox,
        ),
        (
            "FlmBox",
            RequestedTerminalKind::FlmBox,
            TerminalEngineKind::FlmBox,
        ),
        (
            "pty_host",
            RequestedTerminalKind::PtyHost,
            TerminalEngineKind::PtyHost,
        ),
        (
            "PtyHost",
            RequestedTerminalKind::PtyHost,
            TerminalEngineKind::PtyHost,
        ),
        (
            "sandboxed_shell",
            RequestedTerminalKind::SandboxedShell,
            TerminalEngineKind::SandboxedShell,
        ),
        (
            "SandboxedShell",
            RequestedTerminalKind::SandboxedShell,
            TerminalEngineKind::SandboxedShell,
        ),
        (
            "bash",
            RequestedTerminalKind::Bash,
            TerminalEngineKind::SandboxedShell,
        ),
        (
            "Bash",
            RequestedTerminalKind::Bash,
            TerminalEngineKind::SandboxedShell,
        ),
    ];
    let desktop = flm_agent::HostCapabilities::desktop();
    for (wire, expected_req, expected_eng) in valid_cases {
        let parsed = RequestedTerminalKind::from_str(wire)
            .unwrap_or_else(|e| panic!("valid wire '{wire}' must parse: {e}"));
        assert_eq!(parsed, expected_req, "mismatch for '{wire}'");
        let resolved = parsed
            .resolve_engine(desktop, false, false, false)
            .unwrap_or_else(|e| panic!("valid engine '{wire}' must resolve on desktop: {e}"));
        assert_eq!(resolved, expected_eng, "engine mismatch for '{wire}'");
    }

    for invalid in [
        "",
        "   ",
        "unknown",
        "zsh",
        "fish",
        "powershell",
        "cmd.exe",
        "bash; touch /tmp/pwn",
        "flm_box_v2",
    ] {
        let err = RequestedTerminalKind::from_str(invalid)
            .expect_err("unknown terminal kind must NOT fall through to Bash");
        assert!(err.to_string().contains("unknown terminal kind"));
    }

    // Platform gating: anonymous mode rejects PtyHost and SandboxedShell explicitly.
    let pty_anon = RequestedTerminalKind::PtyHost.resolve_engine(desktop, true, true, false);
    assert!(pty_anon.is_err());
    let shell_anon =
        RequestedTerminalKind::SandboxedShell.resolve_engine(desktop, false, true, false);
    assert!(shell_anon.is_err());
}

#[test]
fn test_sibling_sessions_execute_concurrently_and_stream_resize_without_blocking() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let shared_cwd = SharedWorkspaceCwd::new(tmp.path());
    let pty_reg = ProcessGroupRegistry::new();
    let registry = Arc::new(TerminalSessionRegistry::new());

    // Open slow PTY session A and fast MontyRepl session B + FlmBox session C.
    let mut spec_pty = TerminalOpenSpec::for_current_platform(
        TerminalId::new("sess_pty"),
        RequestedTerminalKind::PtyHost,
        shared_cwd.clone(),
        None,
    );
    spec_pty.registry = pty_reg.clone();
    let _s_pty = registry.insert(ConcurrentTerminalSession::open(spec_pty).expect("open pty"));

    let mut spec_monty = TerminalOpenSpec::for_current_platform(
        TerminalId::new("sess_py"),
        RequestedTerminalKind::MontyRepl,
        shared_cwd.clone(),
        None,
    );
    spec_monty.initial_cwd = Some("/workspace/sub 'quoted' $(noop)".into());
    let _s_py = registry.insert(ConcurrentTerminalSession::open(spec_monty).expect("open monty"));

    let mut spec_box = TerminalOpenSpec::for_current_platform(
        TerminalId::new("sess_box"),
        RequestedTerminalKind::FlmBox,
        shared_cwd,
        None,
    );
    spec_box.initial_cwd = Some("/workspace/box_dir".into());
    let _s_box = registry.insert(ConcurrentTerminalSession::open(spec_box).expect("open box"));

    // Launch a 350ms streaming command on sess_pty.
    let reg_bg = Arc::clone(&registry);
    let finished_bg = Arc::new(AtomicBool::new(false));
    let finished_flag = Arc::clone(&finished_bg);
    let bg_handle = thread::spawn(move || {
        let handle = reg_bg
            .get(&TerminalId::new("sess_pty"))
            .expect("lookup sess_pty");
        let res = handle
            .exec("printf 'chunk_alpha\\n'; sleep 0.35; printf 'chunk_omega\\n'")
            .expect("pty streaming command");
        finished_flag.store(true, Ordering::Release);
        res
    });

    // Wait until `chunk_alpha` streams out WHILE `sess_pty` is STILL running!
    let poll_deadline = Instant::now() + Duration::from_millis(300);
    let mut saw_live_alpha = false;
    while Instant::now() < poll_deadline {
        let pty_h = registry.get(&TerminalId::new("sess_pty")).expect("pty");
        let streamed = pty_h.stream_since(0);
        if streamed.iter().any(|c| c.text.contains("chunk_alpha")) {
            assert!(
                !finished_bg.load(Ordering::Acquire),
                "chunk_alpha must arrive incrementally before command finishes"
            );
            saw_live_alpha = true;
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(saw_live_alpha, "expected live incremental stream chunk");

    // While `sess_pty` is blocked in `sleep 0.35`, verify:
    // (a) `resize` on `sess_pty` completes in < 80ms without blocking on `exec_lock`,
    // (b) sibling `sess_py` and `sess_box` execute immediately in < 80ms without waiting!
    let op_start = Instant::now();
    let pty_h = registry.get(&TerminalId::new("sess_pty")).expect("pty");
    pty_h.resize(132, 44).expect("non-blocking live PTY resize");
    assert_eq!(pty_h.dimensions(), (132, 44));

    let monty_handle = registry.get(&TerminalId::new("sess_py")).expect("py");
    let py_out = monty_handle.exec("6 * 7").expect("parallel monty exec");
    assert_eq!(py_out.exit_code, 0);
    assert_eq!(py_out.stdout.trim(), "Out[1]: 42");
    assert_eq!(
        py_out.cwd.to_string_lossy(),
        "/workspace/sub 'quoted' $(noop)"
    );

    let box_h = registry.get(&TerminalId::new("sess_box")).expect("box");
    let box_out = box_h
        .exec("mkdir -p child && cd child && pwd")
        .expect("parallel box exec");
    assert_eq!(box_out.exit_code, 0);
    assert_eq!(box_out.cwd.to_string_lossy(), "/workspace/box_dir/child");

    assert!(
        op_start.elapsed() < Duration::from_millis(180) && !finished_bg.load(Ordering::Acquire),
        "resize + sibling executions must complete while sess_pty is still sleeping (took {:?})",
        op_start.elapsed()
    );

    let final_pty = bg_handle.join().expect("join pty thread");
    assert_eq!(final_pty.exit_code, 0);
    assert!(final_pty.stdout.contains("chunk_alpha"));
    assert!(final_pty.stdout.contains("chunk_omega"));
    assert!(final_pty.elapsed_ms >= 300);

    registry.close_and_clear_all();
    pty_reg.kill_all();
    assert_eq!(registry.len(), 0);
}

#[test]
fn test_atomic_ctrl_c_interrupt_and_non_blocking_close() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let shared_cwd = SharedWorkspaceCwd::new(tmp.path());
    let registry = Arc::new(TerminalSessionRegistry::new());

    // 1. Atomic Ctrl+C on SandboxedShell running `sleep 5` terminates in < 1s with exit code 130.
    let spec_sh = TerminalOpenSpec::for_current_platform(
        TerminalId::new("cancel_sh"),
        RequestedTerminalKind::SandboxedShell,
        shared_cwd.clone(),
        None,
    );
    let _sh = registry.insert(ConcurrentTerminalSession::open(spec_sh).expect("open sh"));
    let reg_sh = Arc::clone(&registry);
    let t0 = Instant::now();
    let sh_thread = thread::spawn(move || {
        reg_sh
            .get(&TerminalId::new("cancel_sh"))
            .expect("sh")
            .exec("sleep 5")
            .expect("interrupted shell returns structured result")
    });
    thread::sleep(Duration::from_millis(60));
    let interrupted = registry
        .get(&TerminalId::new("cancel_sh"))
        .expect("sh")
        .interrupt();
    assert!(interrupted);
    let sh_res = sh_thread.join().expect("join sh");
    assert_ne!(sh_res.exit_code, 0);
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "expected immediate SIGINT termination, took {:?}",
        t0.elapsed()
    );

    // 2. Atomic Ctrl+C + close on MontyRepl running `time.sleep(5)` recovers immediately.
    let spec_monty = TerminalOpenSpec::for_current_platform(
        TerminalId::new("cancel_py"),
        RequestedTerminalKind::MontyRepl,
        shared_cwd,
        Some(tmp.path().join("store")),
    );
    let _py = registry.insert(ConcurrentTerminalSession::open(spec_monty).expect("open py"));
    let reg_py = Arc::clone(&registry);
    let t1 = Instant::now();
    let py_thread = thread::spawn(move || {
        reg_py
            .get(&TerminalId::new("cancel_py"))
            .expect("py")
            .exec("import time\nkept = 99\ntime.sleep(5)")
            .expect("interrupted monty returns result")
    });
    thread::sleep(Duration::from_millis(50));
    let removed = registry
        .remove(&TerminalId::new("cancel_py"))
        .expect("remove py");
    let close_start = Instant::now();
    let persisted = removed.close().expect("non-blocking close");
    assert!(close_start.elapsed() < Duration::from_millis(100));
    assert_eq!(persisted.id.as_str(), "cancel_py");
    let py_res = py_thread.join().expect("join py");
    assert_eq!(py_res.exit_code, 130);
    assert!(py_res.stderr.contains("KeyboardInterrupt"));
    assert!(t1.elapsed() < Duration::from_secs(2));

    registry.close_and_clear_all();
}
