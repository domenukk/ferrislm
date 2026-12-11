// verification-level: V5
//! Integration tests for `L92.E.1`: Cross-Platform Mobile (`iOS`/`Android`) & Browser (`flm-web`)
//! `FlmBox` + `MontyRepl` Terminal Parity (`crates/flm-chat/src/terminal.rs`).
//!
//! Memory footprint: in-memory VFS and lightweight `MontyRepl` evaluations (< 50 MB peak RSS,
//! strictly within the 1 GB `HARD_CEILING_BYTES` budget).
#![cfg(test)]

use flm_agent::{HostCapabilities, ProcessGroupRegistry, terminal::TerminalEngineKind};
use flm_chat::{
    ChatError,
    terminal::{
        SharedWorkspaceCwd, TerminalId, UserTerminalSession, available_terminal_engines,
        select_default_terminal_engine,
    },
};

#[test]
fn test_cross_platform_ios_android_webwasm_and_anonymous_default_to_flm_box_and_monty_repl() {
    let temp = tempfile::tempdir().expect("tempdir creation should succeed");
    let shared_cwd = SharedWorkspaceCwd::new(temp.path());

    let current_caps = HostCapabilities::for_current_platform();
    assert!(
        matches!(
            select_default_terminal_engine(
                current_caps,
                false,
                false,
                flm_chat::terminal::TerminalKind::Bash
            ),
            TerminalEngineKind::SandboxedShell | TerminalEngineKind::FlmBox
        ),
        "for_current_platform() must map to a valid default engine"
    );

    let profiles = [
        ("ios", HostCapabilities::ios(), false),
        ("android", HostCapabilities::android(), false),
        ("web_wasm", HostCapabilities::web_wasm(), false),
        ("desktop_anonymous_mode", HostCapabilities::desktop(), true),
    ];

    for (label, host_caps, anonymous_mode) in profiles {
        let mut session = UserTerminalSession::open_for_platform(
            TerminalId::new(format!("term_{label}")),
            shared_cwd.clone(),
            host_caps,
            anonymous_mode,
        );

        assert_eq!(
            session.engine_kind(),
            TerminalEngineKind::FlmBox,
            "profile '{label}' must default to TerminalEngineKind::FlmBox"
        );
        assert_eq!(
            session.available_engines(),
            vec![TerminalEngineKind::FlmBox, TerminalEngineKind::MontyRepl],
            "profile '{label}' must only expose FlmBox and MontyRepl (zero OS subprocess engines)"
        );
        assert_eq!(
            available_terminal_engines(host_caps, true, anonymous_mode),
            vec![TerminalEngineKind::FlmBox, TerminalEngineKind::MontyRepl],
            "even if full_shell=true is requested, '{label}' must block subprocess engines"
        );

        // Reject OS subprocess engines on sandboxed/anonymous profiles.
        let switch_pty_err = session
            .switch_engine(TerminalEngineKind::PtyHost)
            .expect_err("switching to PtyHost must fail on sandboxed/anonymous profile");
        assert!(matches!(switch_pty_err, ChatError::InvalidArgument { .. }));

        let switch_shell_err = session
            .switch_engine(TerminalEngineKind::SandboxedShell)
            .expect_err("switching to SandboxedShell must fail on sandboxed/anonymous profile");
        assert!(matches!(
            switch_shell_err,
            ChatError::InvalidArgument { .. }
        ));

        // Execute multi-step POSIX pipeline in FlmBox with zero OS subprocess calls.
        let c1 = session
            .write_line("mkdir -p src && echo 'alpha_line' > src/data.txt")
            .expect("FlmBox mkdir + echo redirect should succeed");
        assert!(!c1.is_stderr);

        let c2 = session
            .write_line("cat src/data.txt | grep alpha")
            .expect("FlmBox cat | grep pipeline should succeed");
        assert_eq!(c2.text.trim(), "alpha_line");
        assert_eq!(
            session.subprocess_spawn_count(),
            0,
            "FlmBox execution on '{label}' must spawn 0 OS subprocesses"
        );

        // Switch to MontyRepl and verify stateful Python REPL across lines with zero OS subprocess calls.
        session
            .switch_engine(TerminalEngineKind::MontyRepl)
            .expect("switching to MontyRepl must succeed on all platforms");
        assert_eq!(session.engine_kind(), TerminalEngineKind::MontyRepl);

        let py1 = session
            .write_line("items = [14, 14, 14]")
            .expect("MontyRepl variable assignment should succeed");
        assert!(!py1.is_stderr);

        let py2 = session
            .write_line("sum(items)")
            .expect("MontyRepl stateful expression evaluation should succeed");
        assert_eq!(py2.text.trim(), "Out[2]: 42");
        assert_eq!(
            session.subprocess_spawn_count(),
            0,
            "MontyRepl execution on '{label}' must spawn 0 OS subprocesses"
        );
        assert_eq!(session.blocks().len(), 4);
    }
}

#[test]
fn test_desktop_full_shell_selects_persistent_pty_host_in_chat_session() {
    let temp = tempfile::tempdir().expect("tempdir creation should succeed");
    let sub = temp.path().join("sub_project");
    std::fs::create_dir_all(&sub).expect("creating sub_project dir should succeed");
    let canonical_sub = std::fs::canonicalize(&sub).expect("canonicalize sub_project");

    let shared_cwd = SharedWorkspaceCwd::new(temp.path());
    let registry = ProcessGroupRegistry::new();
    let mut session = UserTerminalSession::open_full_shell(
        TerminalId::new("desktop_pty"),
        shared_cwd,
        registry.clone(),
    );

    assert_eq!(session.engine_kind(), TerminalEngineKind::PtyHost);
    session.resize(120, 40);
    assert_eq!(session.dimensions(), (120, 40));

    let c0 = session
        .write_line("export CHAT_TERM_VAR=ok_77 && cd sub_project")
        .expect("PtyHost export + cd should succeed");
    assert!(!c0.is_stderr);
    let resolved_session_cwd =
        std::fs::canonicalize(session.cwd()).expect("canonicalize session cwd");
    assert_eq!(resolved_session_cwd, canonical_sub);

    let chunk = session
        .write_line("printf '%s|%s\\n' \"$CHAT_TERM_VAR\" \"$(stty size)\"")
        .expect("PtyHost state and stty size query should succeed");
    assert_eq!(chunk.text.trim(), "ok_77|40 120");
    assert_eq!(registry.active_count(), 1);
}

#[test]
fn test_terminal_session_options_builder_and_open_with_options() {
    let temp = tempfile::tempdir().expect("tempdir creation should succeed");
    let shared_cwd = SharedWorkspaceCwd::new(temp.path());

    let opts =
        flm_chat::terminal::TerminalSessionOptions::for_platform(HostCapabilities::ios(), false);
    let session = UserTerminalSession::open_with_options(
        TerminalId::new("ios_opts_session"),
        shared_cwd.clone(),
        opts,
    );
    assert_eq!(session.engine_kind(), TerminalEngineKind::FlmBox);
    assert_eq!(
        session.available_engines(),
        vec![TerminalEngineKind::FlmBox, TerminalEngineKind::MontyRepl]
    );

    let current_opts = flm_chat::terminal::TerminalSessionOptions::for_current_platform(
        flm_chat::terminal::TerminalKind::Python,
        None,
    );
    let py_session = UserTerminalSession::open_with_options(
        TerminalId::new("py_opts_session"),
        shared_cwd,
        current_opts,
    );
    assert_eq!(py_session.engine_kind(), TerminalEngineKind::MontyRepl);
}

#[derive(Debug)]
struct TestTermuxIpcRunner;

impl flm_agent::terminal::TermuxCommandRunner for TestTermuxIpcRunner {
    fn run_termux_command(
        &self,
        effective_command: &str,
        cwd: &std::path::Path,
        env: &[(String, String)],
    ) -> Result<flm_agent::terminal::TermuxIpcOutput, flm_agent::terminal::TerminalError> {
        let mut cmd = std::process::Command::new("sh");
        cmd.arg("-c").arg(effective_command).current_dir(cwd);
        for (k, v) in env {
            cmd.env(k, v);
        }
        let output = cmd
            .output()
            .map_err(|e| flm_agent::terminal::TerminalError::ExecutionFailed(e.to_string()))?;
        Ok(flm_agent::terminal::TermuxIpcOutput {
            stdout: output.stdout,
            stderr: output.stderr,
            exit_code: output.status.code().unwrap_or(1),
        })
    }
}

#[test]
fn test_android_with_termux_bridge_exposes_termux_engine_and_prefix_env() {
    let temp = tempfile::tempdir().expect("tempdir creation should succeed");
    let shared_cwd = SharedWorkspaceCwd::new(temp.path());
    let host = HostCapabilities::android_with_termux_bridge();

    flm_agent::terminal::register_global_termux_ipc_runner(std::sync::Arc::new(
        TestTermuxIpcRunner,
    ));

    let mut session = UserTerminalSession::open_for_platform(
        TerminalId::new("android_termux_session"),
        shared_cwd,
        host,
        false,
    );
    assert_eq!(session.engine_kind(), TerminalEngineKind::TermuxBridge);
    assert_eq!(
        session.available_engines(),
        vec![
            TerminalEngineKind::FlmBox,
            TerminalEngineKind::MontyRepl,
            TerminalEngineKind::SandboxedShell,
            TerminalEngineKind::TermuxBridge,
        ]
    );

    let chunk = session
        .write_line("printf '%s\\n' \"$PREFIX\"")
        .expect("TermuxBridge should execute command over IPC runner with $PREFIX set");
    assert!(!chunk.is_stderr);
    assert_eq!(chunk.text.trim(), flm_common::TERMUX_PREFIX_DIR);
    assert_eq!(session.subprocess_spawn_count(), 1);

    flm_agent::terminal::clear_global_termux_ipc_runner();
}
