// verification-level: V5
//! PTY-free unit tests for CLI tool stream rendering, `TOOL_CARD_TAIL_LINES` live tail,
//! `--verbose` expansion, and `flm chat` tool call/result/approval rendering (`L75.C.2`).
#![cfg(test)]

use std::time::Duration;

use flm_chat::{ApprovalId, ChatEvent, Permission, ToolCallId, ToolName};
use flm_cli::cmd::{
    CliCancelTarget, CliToolStreamRenderer, TOOL_CARD_TAIL_LINES, ToolStreamLine,
    turn_driver::{RenderStyle, render_event_text},
};

#[test]
fn test_cli_render_tool_stream_collapsed_tail_and_verbose_expansion() {
    // 1. Collapsed default (`verbose = false`) shows header `⚙ shell: <command>` and at most `TOOL_CARD_TAIL_LINES` (6) dim indented lines.
    let mut collapsed = CliToolStreamRenderer::new(false);
    let header = collapsed.on_tool_call("call_1", "shell", "cargo test -p flm-ops");
    assert_eq!(header, "⚙ shell: cargo test -p flm-ops");

    // While running, single Ctrl-C targets the running tool call (`Cancel { ToolCall(id), User }`).
    assert_eq!(
        collapsed.cancel_target_for_ctrl_c("turn_42"),
        CliCancelTarget::ToolCall {
            call_id: "call_1".to_owned(),
        }
    );

    let mut last_rendered = String::new();
    for idx in 1..=12 {
        let line = if idx == 11 {
            ToolStreamLine::stderr(format!("warning: line {idx}"))
        } else {
            ToolStreamLine::stdout(format!("compiling crate {idx}"))
        };
        last_rendered = collapsed.on_stream_line("call_1", line);
    }

    let rendered_lines: Vec<&str> = last_rendered.lines().collect();
    assert_eq!(
        rendered_lines.len(),
        1 + TOOL_CARD_TAIL_LINES,
        "collapsed renderer must emit header + exactly TOOL_CARD_TAIL_LINES ({TOOL_CARD_TAIL_LINES}) tail lines"
    );
    assert_eq!(rendered_lines[0], "⚙ shell: cargo test -p flm-ops");
    assert!(
        !last_rendered.contains("compiling crate 6"),
        "older lines outside TOOL_CARD_TAIL_LINES window must be omitted in collapsed view"
    );
    assert!(
        last_rendered.contains("compiling crate 7")
            && last_rendered.contains("warning: line 11")
            && last_rendered.contains("compiling crate 12"),
        "latest TOOL_CARD_TAIL_LINES lines must be present in collapsed tail"
    );
    // Verify stderr line is colored red (`\x1b[31m`) while stdout is dim (`\x1b[90m`).
    assert!(last_rendered.contains("\x1b[31m  │ warning: line 11\x1b[0m"));
    assert!(last_rendered.contains("\x1b[90m  │ compiling crate 12\x1b[0m"));

    let summary = collapsed.on_tool_result("call_1", true, 142, "12 passed; 0 failed");
    assert!(summary.contains("✓") && summary.contains("142ms") && summary.contains("12 passed"));

    // Once the tool call completes, Ctrl-C targets the active turn (`Cancel { Turn(id), User }`).
    assert_eq!(
        collapsed.cancel_target_for_ctrl_c("turn_42"),
        CliCancelTarget::Turn {
            turn_id: "turn_42".to_owned(),
        }
    );

    // 2. `--verbose` (`verbose = true`) expands the full ring buffer without truncation.
    let mut verbose = CliToolStreamRenderer::new(true);
    verbose.on_tool_call("call_v", "shell", "echo 1..12");
    let mut verbose_frame = String::new();
    for idx in 1..=12 {
        verbose_frame =
            verbose.on_stream_line("call_v", ToolStreamLine::stdout(format!("row {idx}")));
    }
    assert_eq!(
        verbose_frame.lines().count(),
        1 + 12,
        "--verbose must render header + all 12 streamed lines"
    );
    assert!(verbose_frame.contains("row 1") && verbose_frame.contains("row 12"));
}

#[test]
fn test_flm_chat_renders_tool_calls_results_and_approvals() {
    let call_ev = ChatEvent::ToolCall {
        id: ToolCallId::new("call_chat_1"),
        name: ToolName::new("shell"),
        args_delta: "{\"command\":\"ls -la\"}".to_owned(),
    };
    let rendered_call = render_event_text(&call_ev, RenderStyle::Chat)
        .expect("flm chat must render ToolCall instead of swallowing it");
    assert!(rendered_call.contains("shell") && rendered_call.contains("ls -la"));

    let res_ev = ChatEvent::ToolResult {
        id: ToolCallId::new("call_chat_1"),
        ok: true,
        preview: "total 42".to_owned(),
        duration: Duration::from_millis(85),
    };
    let rendered_res = render_event_text(&res_ev, RenderStyle::Chat)
        .expect("flm chat must render ToolResult instead of swallowing it");
    assert!(rendered_res.contains("total 42"));

    let approval_ev = ChatEvent::ApprovalRequest {
        id: ApprovalId::new("appr_1"),
        tool: ToolName::new("shell"),
        args: serde_json::json!({"command": "rm -rf build"}),
        permission: Permission::Dangerous,
        config_preview: None,
    };
    let rendered_approval = render_event_text(&approval_ev, RenderStyle::Chat)
        .expect("flm chat must render ApprovalRequest instead of swallowing it");
    assert!(rendered_approval.contains("shell") && rendered_approval.contains("rm -rf build"));
}
