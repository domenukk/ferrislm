// verification-level: V5
//! Integration tests for `L92.A.3`: Interactive Persistent OS PTY (`PtyHostEngine` Unix `openpty`)
//! with `SIGWINCH` Resize, OSC 133 / sentinel framing, and `ProcessGroupRegistry` registration (`L90.C.1`).
#![cfg(test)]

use std::time::Duration;

use flm_agent::{
    ProcessGroupHandle, ProcessGroupRegistry,
    terminal::{
        PtyHostEngine, TerminalBlockStatus, TerminalEngine, TerminalEngineKind, UserTerminalSession,
    },
};

#[test]
fn test_pty_host_persistent_session_retains_export_and_cd_across_commands() {
    let temp = tempfile::tempdir().expect("tempdir creation should succeed");
    let sub_dir = temp.path().join("nested_work");
    std::fs::create_dir_all(&sub_dir).expect("creating nested_work dir should succeed");
    let canonical_sub =
        std::fs::canonicalize(&sub_dir).expect("canonicalizing nested_work should succeed");

    let registry = ProcessGroupRegistry::new();
    let mut engine = PtyHostEngine::with_registry(temp.path(), registry);
    engine.init().expect("PtyHostEngine::init should succeed");

    let block1 = engine
        .exec("export FOO=1; echo \"pid=$$\"")
        .expect("exec export FOO=1 should succeed");
    assert_eq!(block1.engine, TerminalEngineKind::PtyHost);
    assert_eq!(block1.status(), TerminalBlockStatus::Succeeded);
    let out1 = block1.stdout_lossy();
    assert!(
        out1.contains("pid="),
        "expected shell PID in first block stdout, got: {out1}"
    );
    assert_eq!(
        engine.last_osc133_marker(),
        Some("\x1b]133;D;0\x07"),
        "OSC 133 completion marker must close block 1 with exit code 0"
    );

    let block2 = engine
        .exec("cd nested_work")
        .expect("exec cd nested_work should succeed");
    assert_eq!(block2.status(), TerminalBlockStatus::Succeeded);
    let resolved_engine_cwd =
        std::fs::canonicalize(engine.cwd()).expect("canonicalize engine cwd should succeed");
    assert_eq!(
        resolved_engine_cwd, canonical_sub,
        "persistent PTY must track cwd change across commands"
    );

    let block3 = engine
        .exec("printf '%s|%s|%s\\n' \"$FOO\" \"$(pwd)\" \"pid=$$\"")
        .expect("exec reading exported FOO and pwd should succeed");
    assert_eq!(block3.status(), TerminalBlockStatus::Succeeded);
    let out3 = block3.stdout_lossy();
    let expected_prefix = format!("1|{}|", canonical_sub.display());
    assert!(
        out3.trim().starts_with(&expected_prefix),
        "expected exported FOO=1 and nested_work pwd to persist across commands, got: {out3}"
    );
    assert_eq!(
        out1.trim(),
        out3.trim().split('|').nth(2).unwrap_or(""),
        "commands must run in the exact same persistent PTY shell process"
    );
}

#[test]
fn test_pty_host_resize_updates_kernel_tiocswinsz_and_dispatches_sigwinch() {
    let temp = tempfile::tempdir().expect("tempdir creation should succeed");
    let registry = ProcessGroupRegistry::new();
    let mut engine = PtyHostEngine::with_registry(temp.path(), registry);
    engine.init().expect("PtyHostEngine::init should succeed");

    assert_eq!(engine.dimensions(), (80, 24));
    assert_eq!(engine.sigwinch_count(), 0);

    engine
        .resize(120, 40)
        .expect("resize(120, 40) via TIOCSWINSZ should succeed");
    assert_eq!(engine.dimensions(), (120, 40));
    assert_eq!(engine.sigwinch_count(), 1);

    let size_block = engine
        .exec("stty size")
        .expect("stty size on PTY slave should succeed");
    assert_eq!(size_block.status(), TerminalBlockStatus::Succeeded);
    assert_eq!(
        size_block.stdout_lossy().trim(),
        "40 120",
        "kernel PTY slave TIOCGWINSZ (stty size) must reflect resize(120, 40)"
    );

    let env_block = engine
        .exec("printf '%sx%s\\n' \"$COLUMNS\" \"$LINES\"")
        .expect("reading COLUMNS and LINES should succeed");
    assert_eq!(env_block.stdout_lossy().trim(), "120x40");
}

#[test]
fn test_pty_host_process_group_registry_reaps_child_and_descendants_on_drop() {
    let temp = tempfile::tempdir().expect("tempdir creation should succeed");
    let registry = ProcessGroupRegistry::new();

    let (target_pty_pid, target_group_id, spawned_child_pid) = {
        let session = UserTerminalSession::with_full_shell(temp.path(), registry.clone());
        session
            .resize(120, 40)
            .expect("UserTerminalSession::resize(120, 40) should succeed");
        assert_eq!(session.dimensions(), (120, 40));

        let b1 = session
            .execute_user_command("export FOO=persisted_in_session && cd .")
            .expect("first command in full_shell session should succeed");
        assert_eq!(b1.engine, TerminalEngineKind::PtyHost);

        let b2 = session
            .execute_user_command(
                "sleep 30 >/dev/null 2>&1 & __p=$!; __wp=$(cat /proc/$__p/winpid 2>/dev/null || echo \"$__p\"); echo \"$FOO:$__wp\"",
            )
            .expect("spawning background sleep in PTY session should succeed");
        let text = b2.stdout_lossy();
        let trimmed = text.trim();
        let (foo_val, bg_pid_str) = trimmed
            .split_once(':')
            .expect("expected FOO:bg_pid output from PTY command");
        assert_eq!(foo_val, "persisted_in_session");
        let bg_pid: u32 = bg_pid_str
            .trim()
            .parse()
            .expect("background PID must parse as u32");

        let active_pids = registry.active_pids();
        assert_eq!(
            active_pids.len(),
            1,
            "PTY leader PID must be registered in ProcessGroupRegistry"
        );
        let leader_id = active_pids[0];
        let leader_pg = i32::try_from(leader_id).expect("leader_id fits i32");

        assert!(registry.is_registered(leader_id));
        assert!(ProcessGroupHandle::is_process_group_alive(leader_pg));
        assert!(ProcessGroupHandle::is_process_alive(bg_pid));

        (leader_id, leader_pg, bg_pid)
    };

    assert!(
        !registry.is_registered(target_pty_pid),
        "ProcessGroupRegistry must unregister PTY child on session drop"
    );
    assert!(
        ProcessGroupHandle::wait_until_reaped(target_pty_pid, Duration::from_secs(2)),
        "PTY shell leader PID must be reaped on session drop"
    );
    assert!(
        ProcessGroupHandle::wait_until_reaped(spawned_child_pid, Duration::from_secs(2)),
        "background child spawned inside PTY must be killed by ProcessGroupRegistry on drop"
    );
    assert!(
        !ProcessGroupHandle::is_process_group_alive(target_group_id),
        "entire PTY process group must be dead after session drop"
    );
}
