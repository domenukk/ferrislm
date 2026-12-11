// verification-level: V5
//! Integration tests for `L92.B.2`: `WireTurnEvent::TerminalBlockStarted`, `TerminalOutputDelta`,
//! `TerminalBlockFinished`, `StudioSnapshot`, & SSE Streaming.
#![cfg(test)]

use std::path::PathBuf;

use flm_agent::{
    CommandBlockId, DiagnosticSlice, TerminalBlockStatus, TerminalExecutionOrigin,
    TerminalExecutionSink,
    terminal::{DiagnosticSeverity, TerminalEngineKind},
};
use flm_chat::{ChatEvent, SharedWorkspaceCwd, TerminalSessionHub};
use flm_ffi::{
    api::{
        chat_stream::WireTurnEvent,
        workspace_inspect::{
            StudioSnapshot, WireTerminalCommandBlock, inspect_studio_snapshot_json,
        },
    },
    names::{
        SSE_EVENT_TERMINAL_BLOCK_FINISHED, SSE_EVENT_TERMINAL_BLOCK_STARTED,
        SSE_EVENT_TERMINAL_OUTPUT_DELTA,
    },
};

#[test]
fn test_wire_turn_event_terminal_variants_sse_and_studio_snapshot_roundtrip() {
    let temp_dir = tempfile::tempdir().expect("tempdir creation must succeed");
    let shared_cwd = SharedWorkspaceCwd::new(temp_dir.path());
    let hub = TerminalSessionHub::new(shared_cwd, Some(temp_dir.path().to_path_buf()));

    let (tx, mut rx) = tokio::sync::mpsc::channel(64);
    hub.register_event_listener(tx);

    // 1. UserInteractive block via execute_user_command
    let user_block_id = hub
        .execute_user_command("echo user_hello_world")
        .expect("user shell command must succeed");
    assert_eq!(user_block_id, CommandBlockId(1));

    // 2. AgentShell block via TerminalExecutionSink with Rust compiler error
    let shell_block_id = hub.begin_block(
        TerminalExecutionOrigin::AgentShell {
            tool_call_id: String::from("call_agent_shell_42"),
        },
        TerminalEngineKind::SandboxedShell,
        "cargo check -p demo",
        temp_dir.path(),
    );
    assert_eq!(shell_block_id, CommandBlockId(2));
    hub.append_chunk(shell_block_id, "    Checking demo v0.1.0\n", false);
    hub.append_chunk(
        shell_block_id,
        "error[E0425]: cannot find value `missing_var` in this scope\n  --> src/lib.rs:19:13\n",
        true,
    );
    hub.finish_block(
        shell_block_id,
        TerminalBlockStatus::Failed { exit_code: 101 },
        Some(145),
        temp_dir.path(),
    );

    // 3. AgentPython block via TerminalExecutionSink with Python traceback
    let py_block_id = hub.begin_block(
        TerminalExecutionOrigin::AgentPython {
            tool_call_id: String::from("call_agent_python_99"),
        },
        TerminalEngineKind::MontyRepl,
        "print('step 1')\nraise ValueError('bad input')",
        temp_dir.path(),
    );
    assert_eq!(py_block_id, CommandBlockId(3));
    hub.append_chunk(py_block_id, "step 1\n", false);
    hub.append_chunk(
        py_block_id,
        "Traceback (most recent call last):\n  File \"agent_script.py\", line 2, in <module>\nValueError: bad input\n",
        true,
    );
    hub.finish_block(
        py_block_id,
        TerminalBlockStatus::Failed { exit_code: 1 },
        Some(32),
        temp_dir.path(),
    );

    // Drain emitted ChatEvents and test FFI queue + WireTurnEvent + SSE round-trip
    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    assert!(
        events.len() >= 9,
        "expected at least 9 terminal events across 3 blocks, got {}",
        events.len()
    );

    for ev in &events {
        // Test WireTurnEvent enum conversion and SSE framing round-trip
        let wire = WireTurnEvent::from_chat_event(ev);
        let sse_frame = wire.to_sse_frame().expect("SSE framing must succeed");
        match &wire {
            WireTurnEvent::TerminalBlockStarted {
                block_id,
                origin,
                command,
                cwd,
            } => {
                assert!(sse_frame.starts_with(&format!(
                    "event: {SSE_EVENT_TERMINAL_BLOCK_STARTED}\ndata: "
                )));
                assert!(*block_id >= 1 && *block_id <= 3);
                assert_ne!(command, "");
                assert_ne!(cwd, "");
                assert!(matches!(
                    origin,
                    TerminalExecutionOrigin::UserInteractive
                        | TerminalExecutionOrigin::AgentShell { .. }
                        | TerminalExecutionOrigin::AgentPython { .. }
                ));
            }
            WireTurnEvent::TerminalOutputDelta {
                block_id,
                seq,
                text,
                ..
            } => {
                assert!(
                    sse_frame
                        .starts_with(&format!("event: {SSE_EVENT_TERMINAL_OUTPUT_DELTA}\ndata: "))
                );
                assert!(*block_id >= 1 && *block_id <= 3);
                assert!(*seq >= 1);
                assert_ne!(text, "");
            }
            WireTurnEvent::TerminalBlockFinished {
                block_id,
                status,
                duration_ms,
                diagnostic_slices,
            } => {
                assert!(sse_frame.starts_with(&format!(
                    "event: {SSE_EVENT_TERMINAL_BLOCK_FINISHED}\ndata: "
                )));
                assert!(duration_ms.is_some());
                if *block_id == 2 {
                    assert_eq!(*status, TerminalBlockStatus::Failed { exit_code: 101 });
                    assert_eq!(diagnostic_slices.len(), 1);
                    assert_eq!(
                        diagnostic_slices[0].file_path.as_deref(),
                        Some("src/lib.rs")
                    );
                    assert_eq!(diagnostic_slices[0].line, Some(19));
                    assert_eq!(diagnostic_slices[0].column, Some(13));
                    assert_eq!(diagnostic_slices[0].error_code.as_deref(), Some("E0425"));
                } else if *block_id == 3 {
                    assert_eq!(*status, TerminalBlockStatus::Failed { exit_code: 1 });
                    assert_eq!(diagnostic_slices.len(), 1);
                    assert_eq!(
                        diagnostic_slices[0].file_path.as_deref(),
                        Some("agent_script.py")
                    );
                    assert_eq!(diagnostic_slices[0].line, Some(2));
                }
            }
            WireTurnEvent::Envelope(_) => {
                panic!("expected terminal WireTurnEvent variant, got Envelope");
            }
        }

        let parsed_wire =
            WireTurnEvent::from_sse_frame(&sse_frame).expect("SSE frame parse must succeed");
        assert_eq!(parsed_wire, wire);
        let roundtripped_chat_ev = parsed_wire
            .to_terminal_chat_event()
            .expect("terminal WireTurnEvent must convert back to ChatEvent");
        assert_eq!(&roundtripped_chat_ev, ev);

        // The JSON a Dart turn stream carries for `ev` decodes back to the same event.
        let stream_json =
            flm_ffi::WireTurnEvent::json_for(ev).expect("terminal event must serialize");
        let stream_wire: WireTurnEvent = serde_json::from_str(&stream_json)
            .expect("turn stream JSON must parse as WireTurnEvent");
        assert_eq!(
            stream_wire
                .to_terminal_chat_event()
                .expect("turn stream wire event must convert to ChatEvent"),
            *ev
        );
    }

    verify_studio_snapshot_and_synthetic_slice(&hub);
}

fn verify_studio_snapshot_and_synthetic_slice(hub: &TerminalSessionHub) {
    // Verify StudioSnapshot hydration (`terminal_blocks: Vec<WireTerminalCommandBlock>`)
    let snapshot_json =
        inspect_studio_snapshot_json(hub).expect("StudioSnapshot JSON serialization must succeed");
    let snapshot: StudioSnapshot =
        serde_json::from_str(&snapshot_json).expect("StudioSnapshot JSON must deserialize");

    assert_eq!(
        snapshot.terminal_blocks.len(),
        3,
        "StudioSnapshot must hydrate all 3 ordered terminal blocks"
    );
    assert_eq!(snapshot.terminal_blocks[0].id, 1);
    assert_eq!(
        snapshot.terminal_blocks[0].origin,
        TerminalExecutionOrigin::UserInteractive
    );
    assert!(
        snapshot.terminal_blocks[0]
            .stdout
            .contains("user_hello_world")
    );

    assert_eq!(snapshot.terminal_blocks[1].id, 2);
    assert_eq!(
        snapshot.terminal_blocks[1].origin,
        TerminalExecutionOrigin::AgentShell {
            tool_call_id: String::from("call_agent_shell_42")
        }
    );
    assert_eq!(snapshot.terminal_blocks[1].diagnostic_slices.len(), 1);
    assert_eq!(
        snapshot.terminal_blocks[1].diagnostic_slices[0]
            .file_path
            .as_deref(),
        Some("src/lib.rs")
    );

    assert_eq!(snapshot.terminal_blocks[2].id, 3);
    assert_eq!(
        snapshot.terminal_blocks[2].origin,
        TerminalExecutionOrigin::AgentPython {
            tool_call_id: String::from("call_agent_python_99")
        }
    );
    assert_eq!(snapshot.terminal_blocks[2].diagnostic_slices.len(), 1);
    assert_eq!(
        snapshot.terminal_blocks[2].diagnostic_slices[0]
            .file_path
            .as_deref(),
        Some("agent_script.py")
    );

    // Verify WireTerminalCommandBlock::to_domain round-trip
    for wire_block in &snapshot.terminal_blocks {
        let domain = wire_block.to_domain();
        let re_encoded = WireTerminalCommandBlock::from_domain(&domain);
        assert_eq!(&re_encoded, wire_block);
    }

    // Also test synthetic DiagnosticSlice roundtrip on TerminalBlockFinished
    let synthetic_ev = ChatEvent::TerminalBlockFinished {
        block_id: CommandBlockId(77),
        status: TerminalBlockStatus::Failed { exit_code: 2 },
        duration_ms: Some(12),
        diagnostic_slices: vec![DiagnosticSlice::new(
            Some(
                PathBuf::from("crates/demo/src/lib.rs")
                    .to_string_lossy()
                    .into_owned(),
            ),
            Some(10),
            Some(4),
            DiagnosticSeverity::Error,
            Some(String::from("E0308")),
            "expected `usize`, found `u32`",
            "error[E0308]: expected `usize`, found `u32`\n  --> crates/demo/src/lib.rs:10:4",
        )],
    };
    let synthetic_wire = WireTurnEvent::from_chat_event(&synthetic_ev);
    let synthetic_sse = synthetic_wire
        .to_sse_frame()
        .expect("synthetic SSE frame must succeed");
    let decoded_synthetic =
        WireTurnEvent::from_sse_frame(&synthetic_sse).expect("synthetic SSE decode must succeed");
    assert_eq!(decoded_synthetic, synthetic_wire);
}
