// verification-level: V5
//! Acceptance test verifying 4-engine terminal execution, structured command block framing,
//! and compiler/traceback diagnostic slicing (`L92.A.1`, `L92.A.2`).
#![cfg(test)]

use std::str::FromStr;

use flm_agent::terminal::{
    CommandBlockId, CommandBlockIdGenerator, DiagnosticSeverity, FlmBoxEngine, MontyReplEngine,
    ParseTerminalEngineError, PtyHostEngine, SandboxedShellEngine, TerminalCommandBlock,
    TerminalEngine, TerminalEngineKind, TerminalEvent, TerminalExecutionOrigin,
    TerminalTracebackSlicer, TermuxBridgeEngine, build_termux_path_env, create_engine,
    translate_pkg_command,
};

#[test]
fn test_terminal_engine_kind_enum_and_serde() -> Result<(), Box<dyn std::error::Error>> {
    let kinds = [
        (TerminalEngineKind::FlmBox, "flm_box"),
        (TerminalEngineKind::MontyRepl, "monty_repl"),
        (TerminalEngineKind::SandboxedShell, "sandboxed_shell"),
        (TerminalEngineKind::PtyHost, "pty_host"),
        (TerminalEngineKind::TermuxBridge, "termux_bridge"),
    ];

    for (kind, canonical_str) in kinds {
        assert_eq!(kind.as_str(), canonical_str);
        assert_eq!(format!("{kind}"), canonical_str);

        // Serde roundtrip
        let json = serde_json::to_string(&kind)?;
        assert_eq!(json, format!("\"{canonical_str}\""));
        let deserialized: TerminalEngineKind = serde_json::from_str(&json)?;
        assert_eq!(deserialized, kind);
    }

    // Serde aliases
    let bash_parsed: TerminalEngineKind = serde_json::from_str("\"bash\"")?;
    assert_eq!(bash_parsed, TerminalEngineKind::SandboxedShell);

    let python_parsed: TerminalEngineKind = serde_json::from_str("\"python\"")?;
    assert_eq!(python_parsed, TerminalEngineKind::MontyRepl);

    let system_pty_parsed: TerminalEngineKind = serde_json::from_str("\"system_pty\"")?;
    assert_eq!(system_pty_parsed, TerminalEngineKind::PtyHost);

    let termux_parsed: TerminalEngineKind = serde_json::from_str("\"termux\"")?;
    assert_eq!(termux_parsed, TerminalEngineKind::TermuxBridge);
    assert!(termux_parsed.is_termux_bridge());
    assert!(termux_parsed.is_host_process());
    assert!(!termux_parsed.is_in_process());

    // FromStr
    assert_eq!(
        TerminalEngineKind::from_str("flm_box")?,
        TerminalEngineKind::FlmBox
    );
    assert_eq!(
        TerminalEngineKind::from_str("monty")?,
        TerminalEngineKind::MontyRepl
    );
    assert_eq!(
        TerminalEngineKind::from_str("sandboxed")?,
        TerminalEngineKind::SandboxedShell
    );
    assert_eq!(
        TerminalEngineKind::from_str("pty")?,
        TerminalEngineKind::PtyHost
    );
    assert_eq!(
        TerminalEngineKind::from_str("termux")?,
        TerminalEngineKind::TermuxBridge
    );
    assert_eq!(
        TerminalEngineKind::from_str("termux_bridge")?,
        TerminalEngineKind::TermuxBridge
    );

    let invalid_err: Result<TerminalEngineKind, ParseTerminalEngineError> =
        TerminalEngineKind::from_str("unknown_backend");
    assert!(invalid_err.is_err());

    Ok(())
}

#[test]
fn test_flm_box_engine_execution_and_events() -> Result<(), Box<dyn std::error::Error>> {
    let mut engine = FlmBoxEngine::new();
    assert_eq!(engine.engine_kind(), TerminalEngineKind::FlmBox);
    engine.init()?;

    let block = engine.exec("echo 'hello from flm-box' > /workspace/hello.txt")?;
    assert_eq!(block.engine, TerminalEngineKind::FlmBox);
    assert!(block.is_success());
    assert_eq!(block.exit_code, Some(0));

    let cat_block = engine.exec("cat /workspace/hello.txt")?;
    assert!(cat_block.is_success());
    assert_eq!(cat_block.stdout_lossy().trim(), "hello from flm-box");

    let streamed = engine.stream_output();
    assert_ne!(streamed.len(), 0);

    let events = engine.drain_events();
    assert_ne!(events.len(), 0);
    let has_exit = events
        .iter()
        .any(|e| matches!(e, TerminalEvent::Exit { exit_code: 0 }));
    assert!(has_exit);

    Ok(())
}

#[test]
fn test_monty_repl_engine_stateful_persistence() -> Result<(), Box<dyn std::error::Error>> {
    let mut engine = MontyReplEngine::new();
    assert_eq!(engine.engine_kind(), TerminalEngineKind::MontyRepl);
    engine.init()?;

    // Step 1: Assign variable x
    let block1 = engine.exec("x = 21")?;
    assert!(block1.is_success());
    assert_eq!(block1.exit_code, Some(0));

    // Step 2: Read and multiply variable x
    let block2 = engine.exec("x * 2")?;
    assert!(block2.is_success());
    assert_eq!(block2.exit_code, Some(0));
    assert!(block2.stdout_lossy().contains("42"));

    // Step 3: Trigger Python exception and verify diagnostic slicing
    let error_block = engine.exec("10 / 0")?;
    assert!(!error_block.is_success());
    assert_eq!(error_block.exit_code, Some(1));
    assert_ne!(error_block.diagnostics.len(), 0);
    assert_eq!(
        error_block.diagnostics[0].error_code.as_deref(),
        Some("ZeroDivisionError")
    );

    let events = engine.drain_events();
    assert_ne!(events.len(), 0);

    Ok(())
}

#[test]
fn test_sandboxed_shell_engine_execution() -> Result<(), Box<dyn std::error::Error>> {
    let mut engine = SandboxedShellEngine::default();
    assert_eq!(engine.engine_kind(), TerminalEngineKind::SandboxedShell);
    engine.init()?;

    let block = engine.exec("echo 'sandboxed shell running'")?;
    assert!(block.is_success());
    assert_eq!(block.exit_code, Some(0));
    assert!(block.stdout_lossy().contains("sandboxed shell running"));

    let failed_block = engine.exec("exit 7")?;
    assert!(!failed_block.is_success());
    assert_eq!(failed_block.exit_code, Some(7));

    let events = engine.drain_events();
    assert_ne!(events.len(), 0);

    Ok(())
}

#[test]
fn test_pty_host_engine_execution() -> Result<(), Box<dyn std::error::Error>> {
    let mut engine = PtyHostEngine::default();
    assert_eq!(engine.engine_kind(), TerminalEngineKind::PtyHost);
    engine.init()?;

    let block = engine.exec("echo 'pty host running'")?;
    assert!(block.is_success());
    assert_eq!(block.exit_code, Some(0));
    assert!(block.stdout_lossy().contains("pty host running"));

    let streamed = engine.stream_output();
    assert_ne!(streamed.len(), 0);

    Ok(())
}

#[test]
fn test_terminal_command_block_framing_and_provenance() {
    let id_gen = CommandBlockIdGenerator::new();
    let id1 = id_gen.allocate_next();
    let id2 = id_gen.allocate_next();
    assert_eq!(id1, CommandBlockId::new(1));
    assert_eq!(id1.next(), CommandBlockId::new(2));
    assert_eq!(id1.as_u64(), 1);
    assert_eq!(id2.as_u64(), 2);
    assert_eq!(format!("{id1}"), "1");

    let origin = TerminalExecutionOrigin::AgentShell {
        tool_call_id: "call_abc123".to_owned(),
    };
    assert_eq!(origin.kind_label(), "agent_shell");

    let subagent_origin = TerminalExecutionOrigin::Subagent {
        run_id: "sub_01".to_owned(),
        role: "tester".to_owned(),
        tool_call_id: "call_sub99".to_owned(),
    };
    assert_eq!(subagent_origin.kind_label(), "subagent");

    let block = TerminalCommandBlock::new(
        id1,
        TerminalEngineKind::FlmBox,
        "ls -la",
        origin,
        (1_700_000_000_000, 15),
        (b"total 0\n".to_vec(), Vec::new()),
        (Some(0), Vec::new()),
    );

    assert!(block.is_success());
    assert_eq!(block.stdout_lossy(), "total 0\n");
    assert!(block.stderr_lossy().is_empty());
    assert_eq!(block.combined_output(), "total 0\n");
}

#[test]
fn test_traceback_slicer_rust_diagnostics() {
    let raw_rust = r"
error[E0432]: unresolved import `foo::bar`
 --> src/main.rs:12:5
  |
12 | use foo::bar;
  |     ^^^^^^^^ no `bar` in `foo`

warning: unused variable: `num`
 --> src/main.rs:20:9
  |
20 |     let num = 42;
  |         ^^^ help: if this is intentional, prefix it with an underscore: `_num`
";

    let slices = TerminalTracebackSlicer::slice(raw_rust);
    assert_eq!(slices.len(), 2);

    let err = &slices[0];
    assert_eq!(err.severity, DiagnosticSeverity::Error);
    assert_eq!(err.file_path.as_deref(), Some("src/main.rs"));
    assert_eq!(err.line, Some(12));
    assert_eq!(err.column, Some(5));
    assert_eq!(err.error_code.as_deref(), Some("E0432"));
    assert!(err.message.contains("unresolved import `foo::bar`"));

    let warn = &slices[1];
    assert_eq!(warn.severity, DiagnosticSeverity::Warning);
    assert_eq!(warn.file_path.as_deref(), Some("src/main.rs"));
    assert_eq!(warn.line, Some(20));
    assert_eq!(warn.column, Some(9));
    assert!(warn.message.contains("unused variable"));
}

#[test]
fn test_traceback_slicer_python_traceback() {
    let raw_py = r#"
Traceback (most recent call last):
  File "ferrislm/agent.py", line 88, in run_task
    result = execute_action()
  File "ferrislm/action.py", line 42, in execute_action
    raise ValueError("invalid parameter supplied")
ValueError: invalid parameter supplied
"#;

    let slices = TerminalTracebackSlicer::slice(raw_py);
    assert_eq!(slices.len(), 1);

    let diag = &slices[0];
    assert_eq!(diag.severity, DiagnosticSeverity::Error);
    assert_eq!(diag.file_path.as_deref(), Some("ferrislm/action.py"));
    assert_eq!(diag.line, Some(42));
    assert_eq!(diag.error_code.as_deref(), Some("ValueError"));
    assert_eq!(diag.message, "invalid parameter supplied");
}

#[test]
fn test_traceback_slicer_gcc_clang_diagnostics() {
    let raw_c = r"
src/main.c:15:5: error: unknown type name 'foo_t'
   15 |     foo_t x = 0;
      |     ^~~~~
src/main.c:22:9: warning: unused variable 'y'
   22 |     int y = 1;
      |         ^
";

    let slices = TerminalTracebackSlicer::slice(raw_c);
    assert_eq!(slices.len(), 2);

    let err = &slices[0];
    assert_eq!(err.severity, DiagnosticSeverity::Error);
    assert_eq!(err.file_path.as_deref(), Some("src/main.c"));
    assert_eq!(err.line, Some(15));
    assert_eq!(err.column, Some(5));
    assert_eq!(err.message, "unknown type name 'foo_t'");

    let warn = &slices[1];
    assert_eq!(warn.severity, DiagnosticSeverity::Warning);
    assert_eq!(warn.file_path.as_deref(), Some("src/main.c"));
    assert_eq!(warn.line, Some(22));
    assert_eq!(warn.column, Some(9));
    assert_eq!(warn.message, "unused variable 'y'");
}

#[test]
fn test_engine_factory() {
    let b1 = create_engine(TerminalEngineKind::FlmBox);
    assert_eq!(b1.engine_kind(), TerminalEngineKind::FlmBox);

    let b2 = create_engine(TerminalEngineKind::MontyRepl);
    assert_eq!(b2.engine_kind(), TerminalEngineKind::MontyRepl);

    let b3 = create_engine(TerminalEngineKind::SandboxedShell);
    assert_eq!(b3.engine_kind(), TerminalEngineKind::SandboxedShell);

    let b4 = create_engine(TerminalEngineKind::PtyHost);
    assert_eq!(b4.engine_kind(), TerminalEngineKind::PtyHost);

    let b5 = create_engine(TerminalEngineKind::TermuxBridge);
    assert_eq!(b5.engine_kind(), TerminalEngineKind::TermuxBridge);
}

#[derive(Debug)]
struct HostShTermuxIpcRunner;

impl flm_agent::terminal::TermuxCommandRunner for HostShTermuxIpcRunner {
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
fn test_termux_bridge_engine_and_pkg_command_translation() -> Result<(), Box<dyn std::error::Error>>
{
    assert_eq!(
        translate_pkg_command("pkg install ripgrep fd jq"),
        "apt install -y ripgrep fd jq"
    );
    assert_eq!(
        translate_pkg_command("pkg search rust"),
        "apt-cache search rust"
    );
    assert_eq!(translate_pkg_command("pkg update"), "apt update");
    assert_eq!(translate_pkg_command("pkg upgrade"), "apt full-upgrade -y");
    assert_eq!(
        translate_pkg_command("pkg list-installed"),
        "apt list --installed"
    );
    assert_eq!(
        translate_pkg_command("pkg files openssl"),
        "dpkg -L openssl"
    );

    let path_env = build_termux_path_env();
    assert!(path_env.starts_with(flm_common::TERMUX_BIN_DIR));

    // Without a registered TermuxCommandRunner IPC bridge or /data/data/com.termux/files/usr/bin/bash,
    // TermuxBridgeEngine must fail loudly instead of silently falling back to host sh.
    flm_agent::terminal::clear_global_termux_ipc_runner();
    if !std::path::Path::new(flm_agent::terminal::TERMUX_BASH_BINARY).is_file() {
        let mut unconfigured = TermuxBridgeEngine::default();
        let err = unconfigured
            .exec("printf '%s\\n' \"$PREFIX\"")
            .expect_err("unconfigured TermuxBridgeEngine without IPC runner must fail loudly");
        assert!(err.to_string().contains("Termux"));
    }

    let cwd = std::env::current_dir()?;
    let mut engine =
        TermuxBridgeEngine::with_runner(cwd, std::sync::Arc::new(HostShTermuxIpcRunner));
    assert_eq!(engine.engine_kind(), TerminalEngineKind::TermuxBridge);
    assert_eq!(
        engine.prefix_dir(),
        std::path::Path::new(flm_common::TERMUX_PREFIX_DIR)
    );
    engine.init()?;

    let block = engine.exec("printf '%s\\n' \"$PREFIX\"")?;
    assert!(block.is_success());
    assert_eq!(block.engine, TerminalEngineKind::TermuxBridge);
    assert_eq!(block.stdout_lossy().trim(), flm_common::TERMUX_PREFIX_DIR);

    Ok(())
}
