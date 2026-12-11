// verification-level: V5
//! Integration tests for `L92.B.1`: `TerminalSessionHub` & `TerminalExecutionSink`
//! Real-Time Tee for `ShellTool` (`AgentShell`) and `PythonTool` (`AgentPython` + `PythonLogStreamSink`).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    AgentConfig, CancellationToken, Policy, TerminalBlockStatus, TerminalExecutionOrigin,
    TerminalExecutionSink, ToolOutcome, ToolRegistry, delivery_guard::AsyncExecutionContext,
};
use flm_chat::{
    ChatEvent, SharedWorkspaceCwd, TerminalSessionHub, ToolCallId, ToolName,
    ownership::dispatch_tool_with_token,
};

#[tokio::test]
async fn test_shell_and_python_tools_tee_live_blocks_chunks_and_diagnostics_to_terminal_hub() {
    let temp_dir = tempfile::tempdir().expect("tempdir creation must succeed");
    let shared_cwd = SharedWorkspaceCwd::new(temp_dir.path());
    let hub = Arc::new(TerminalSessionHub::new(
        shared_cwd,
        Some(temp_dir.path().to_path_buf()),
    ));

    let sink_dyn: Arc<dyn TerminalExecutionSink> = hub.clone();
    let exec_ctx = AsyncExecutionContext::new("run_l92_b1").with_terminal_sink(sink_dyn);
    let mut policy = Policy::permissive();
    policy.set_active_workspace(Some(temp_dir.path().to_path_buf()));

    let mut agent_cfg = AgentConfig::default();
    agent_cfg.sandbox.app_local_root = temp_dir.path().to_string_lossy().into_owned();
    let registry =
        ToolRegistry::with_builtins_and_config(policy, &agent_cfg).with_execution_context(exec_ctx);

    let (turn_tx, mut turn_rx) = tokio::sync::mpsc::channel(128);
    hub.register_event_listener(turn_tx.clone());
    let cancel_token = CancellationToken::new();

    // 1. Execute ShellTool (failing command with Rust compiler diagnostic on stderr)
    let shell_call_id = ToolCallId::new("call_shell_diag_01");
    let shell_args = serde_json::json!({
        "command": "printf 'compiling crate...\\n'; printf 'error[E0308]: mismatched types\\n  --> src/main.rs:42:9\\n' >&2; exit 1"
    });
    let (shell_outcome, _stream_events, _cancelled) = dispatch_tool_with_token(
        &registry,
        &ToolName::new("shell"),
        &shell_args,
        &shell_call_id,
        &turn_tx,
        &cancel_token,
    )
    .await;
    assert!(
        matches!(&shell_outcome, ToolOutcome::Succeeded(_))
            || matches!(&shell_outcome, ToolOutcome::Err(err) if !err.to_string().is_empty()),
        "shell command should complete with exit_code=1 or Err: {shell_outcome:?}"
    );

    // 2. Execute PythonTool (succeeding script with print stdout via PythonLogStreamSink)
    let py_ok_call_id = ToolCallId::new("call_python_ok_02");
    let py_ok_args = serde_json::json!({
        "code": "print('live-python-stdout-alpha')\nprint('live-python-stdout-beta')\n21 * 2"
    });
    let (py_ok_outcome, _py_events, _py_cancelled) = dispatch_tool_with_token(
        &registry,
        &ToolName::new("python"),
        &py_ok_args,
        &py_ok_call_id,
        &turn_tx,
        &cancel_token,
    )
    .await;
    assert!(
        matches!(&py_ok_outcome, ToolOutcome::Succeeded(_)),
        "valid python script must succeed: {py_ok_outcome:?}"
    );

    // 3. Execute PythonTool (failing script that prints stdout then raises ZeroDivisionError)
    let py_err_call_id = ToolCallId::new("call_python_err_03");
    let py_err_args = serde_json::json!({
        "code": "print('before-zero-div')\n1 / 0"
    });
    let (py_err_outcome, _py_err_events, _py_err_cancelled) = dispatch_tool_with_token(
        &registry,
        &ToolName::new("python"),
        &py_err_args,
        &py_err_call_id,
        &turn_tx,
        &cancel_token,
    )
    .await;
    assert!(
        matches!(&py_err_outcome, ToolOutcome::Err(err) if !err.to_string().is_empty()),
        "division by zero python script must report Err outcome: {py_err_outcome:?}"
    );

    // Verify all 3 blocks are recorded in TerminalSessionHub in exact order
    let blocks = hub.blocks();
    assert_eq!(blocks.len(), 3, "expected 3 terminal command blocks");

    // Block 0: AgentShell
    assert_eq!(
        blocks[0].origin,
        TerminalExecutionOrigin::AgentShell {
            tool_call_id: String::from("call_shell_diag_01")
        }
    );
    assert!(blocks[0].stdout_lossy().contains("compiling crate..."));
    assert!(
        blocks[0]
            .stderr_lossy()
            .contains("error[E0308]: mismatched types")
    );
    assert_eq!(
        blocks[0].status(),
        TerminalBlockStatus::Failed { exit_code: 1 }
    );
    assert!(
        !blocks[0].diagnostics.is_empty(),
        "TerminalTracebackSlicer must extract Rust diagnostic slice on finish_block"
    );
    assert_eq!(
        blocks[0].diagnostics[0].file_path.as_deref(),
        Some("src/main.rs")
    );
    assert_eq!(blocks[0].diagnostics[0].line, Some(42));
    assert_eq!(blocks[0].diagnostics[0].column, Some(9));
    assert_eq!(
        blocks[0].diagnostics[0].error_code.as_deref(),
        Some("E0308")
    );

    // Block 1: AgentPython (Succeeded)
    assert_eq!(
        blocks[1].origin,
        TerminalExecutionOrigin::AgentPython {
            tool_call_id: String::from("call_python_ok_02")
        }
    );
    assert!(
        blocks[1]
            .stdout_lossy()
            .contains("live-python-stdout-alpha")
    );
    assert!(blocks[1].stdout_lossy().contains("live-python-stdout-beta"));
    assert_eq!(blocks[1].status(), TerminalBlockStatus::Succeeded);

    // Block 2: AgentPython (Failed with traceback DiagnosticSlice)
    assert_eq!(
        blocks[2].origin,
        TerminalExecutionOrigin::AgentPython {
            tool_call_id: String::from("call_python_err_03")
        }
    );
    assert!(blocks[2].stdout_lossy().contains("before-zero-div"));
    assert!(
        blocks[2]
            .stderr_lossy()
            .contains("Traceback (most recent call last):")
    );
    assert_eq!(
        blocks[2].status(),
        TerminalBlockStatus::Failed { exit_code: 1 }
    );
    assert!(
        !blocks[2].diagnostics.is_empty(),
        "TerminalTracebackSlicer must extract Python traceback diagnostic slice on finish_block"
    );
    assert_eq!(
        blocks[2].diagnostics[0].file_path.as_deref(),
        Some("agent_script.py")
    );

    // Verify real-time ChatEvent stream received TerminalBlockStarted, TerminalOutputDelta, TerminalBlockFinished
    let mut collected_events = Vec::new();
    while let Ok(ev) = turn_rx.try_recv() {
        collected_events.push(ev);
    }

    let started_count = collected_events
        .iter()
        .filter(|e| matches!(e, ChatEvent::TerminalBlockStarted { .. }))
        .count();
    let delta_count = collected_events
        .iter()
        .filter(|e| matches!(e, ChatEvent::TerminalOutputDelta { .. }))
        .count();
    let finished_count = collected_events
        .iter()
        .filter(|e| matches!(e, ChatEvent::TerminalBlockFinished { .. }))
        .count();

    assert_eq!(started_count, 3, "must emit 3 TerminalBlockStarted events");
    assert!(
        delta_count >= 4,
        "must emit live TerminalOutputDelta events for shell and python chunks (got {delta_count})"
    );
    assert_eq!(
        finished_count, 3,
        "must emit 3 TerminalBlockFinished events"
    );

    let scrollback = hub.scrollback_text();
    assert!(scrollback.contains("compiling crate..."));
    assert!(scrollback.contains("live-python-stdout-alpha"));
    assert!(scrollback.contains("before-zero-div"));
}
