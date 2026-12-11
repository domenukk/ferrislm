// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L92.C.2`: `Zone 2` `<recent_terminal_activity>` Auto-Digest
//! (`<= 128` tokens) and `share_with_agent` privacy gate.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    CharTokenEstimator, ContentPart, ContextBudgetConfig, ContextPlanner,
    MAX_RECENT_TERMINAL_ACTIVITY_TOKENS, Message, Role, TerminalExecutionOrigin,
    TerminalExecutionSink, TokenCounter, UserTerminalSession, terminal::TerminalEngineKind,
};

#[test]
fn zone2_recent_terminal_activity_digest_injects_under_128_tokens_and_respects_privacy_gate() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let session = Arc::new(UserTerminalSession::with_id_and_cwd(
        "term_zone2",
        temp.path(),
    ));
    let sink: Arc<dyn TerminalExecutionSink> = session.clone();

    let counter = CharTokenEstimator;
    let planner = ContextPlanner::new(ContextBudgetConfig::default(), Arc::new(CharTokenEstimator))
        .with_terminal_sink(Arc::clone(&sink));

    // Add noisy output blocks first to verify strict <= 128 token budget enforcement
    for idx in 0..8 {
        let _id = session.record_user_command(
            TerminalEngineKind::FlmBox,
            &format!("python3 scripts/heavy_benchmark_step_{idx}.py --verbose --iterations=1000"),
            &"stdout line ".repeat(60),
            &format!("RuntimeError: failure at iteration {idx} in benchmark_runner.py:42\n"),
            1,
            20,
        );
    }

    // Record user terminal commands including a compiler failure with diagnostic span
    let ok_block = session.record_user_command(
        TerminalEngineKind::FlmBox,
        "cargo check -p flm-common",
        "Checking flm-common v0.1.0\nFinished `dev` profile\n",
        "",
        0,
        42,
    );
    let fail_block = session.record_user_command(
        TerminalEngineKind::SandboxedShell,
        "cargo test -p flm-agent --test broken_compile",
        "",
        "error[E0308]: mismatched types\n  --> crates/flm-agent/src/lib.rs:88:12\n   |\n88 |     return \"wrong\";\n   |            ^^^^^^^ expected `usize`, found `&str`\n",
        101,
        115,
    );

    let base_messages = vec![
        Message::new(Role::System, "You are a helpful coding assistant."),
        Message::user("Why did my cargo test fail in the terminal?"),
    ];

    // 1. When `share_with_agent == false`, zero tokens are injected into Zone 2
    session.set_share_with_agent(false);
    assert!(
        planner
            .render_recent_terminal_activity(sink.as_ref())
            .is_none(),
        "must not render terminal digest when share_with_agent == false"
    );
    let (private_planned, _) = planner
        .plan_and_compact(&base_messages, &[])
        .expect("planning with private terminal should succeed");
    for msg in &private_messages(&private_planned) {
        assert!(
            !msg.contains("<recent_terminal_activity"),
            "Zone 2 must not contain <recent_terminal_activity> when share_with_agent == false"
        );
    }

    // 2. Enable `share_with_agent == true`: `<recent_terminal_activity>` is injected into Zone 2
    session.set_share_with_agent(true);
    let rendered = planner
        .render_recent_terminal_activity(sink.as_ref())
        .expect("digest should be rendered when share_with_agent == true");

    let token_count = counter.count_tokens(&rendered) as usize;
    assert!(
        token_count <= MAX_RECENT_TERMINAL_ACTIVITY_TOKENS,
        "<recent_terminal_activity> digest must be <= {MAX_RECENT_TERMINAL_ACTIVITY_TOKENS} tokens, got {token_count}:\n{rendered}"
    );
    assert!(rendered.starts_with("<recent_terminal_activity"));
    assert!(rendered.ends_with("</recent_terminal_activity>"));
    assert!(
        rendered.contains(&format!("id=\"{}\"", fail_block.0)),
        "digest should contain failing block ID {}, got:\n{rendered}",
        fail_block.0
    );
    assert!(
        rendered.contains("status=\"failed\"") && rendered.contains("exit_code=\"101\""),
        "digest should include exit status and exit_code, got:\n{rendered}"
    );
    assert!(
        rendered.contains("<diagnostic") && rendered.contains("E0308"),
        "digest should include top diagnostic span from TerminalTracebackSlicer, got:\n{rendered}"
    );

    // 3. Plan messages through `ContextPlanner::plan_and_compact` and verify Zone 2 injection + watermark advance
    let (planned_turn_1, _) = planner
        .plan_and_compact(&base_messages, &[])
        .expect("planning turn 1 should succeed");
    let combined_turn_1 = private_messages(&planned_turn_1).join("\n");
    assert!(
        combined_turn_1.contains("<recent_terminal_activity"),
        "planned Zone 2 message must contain <recent_terminal_activity>"
    );
    assert!(
        session.last_agent_seen_block_id() >= fail_block.0 && fail_block.0 > ok_block.0,
        "watermark must advance to latest seen block ID"
    );

    // 4. Subsequent turn with no new terminal activity injects 0 extra tokens
    let (planned_turn_2, _) = planner
        .plan_and_compact(&base_messages, &[])
        .expect("planning turn 2 with no new commands should succeed");
    let combined_turn_2 = private_messages(&planned_turn_2).join("\n");
    assert!(
        !combined_turn_2.contains("<recent_terminal_activity"),
        "subsequent turn without new terminal commands must not re-inject <recent_terminal_activity>"
    );

    // 5. Executing one new command after turn 2 injects only the new block
    let next_block = session
        .exec_in_terminal(
            TerminalExecutionOrigin::UserInteractive,
            TerminalEngineKind::FlmBox,
            "echo fixed_build",
            None,
        )
        .expect("exec_in_terminal should succeed");
    let (planned_turn_3, _) = planner
        .plan_and_compact(&base_messages, &[])
        .expect("planning turn 3 after new command should succeed");
    let combined_turn_3 = private_messages(&planned_turn_3).join("\n");
    assert!(
        combined_turn_3.contains(&format!("id=\"{}\"", next_block.id.0)),
        "turn 3 digest must include new block ID {}",
        next_block.id.0
    );
    assert!(
        !combined_turn_3.contains(&format!("id=\"{}\"", ok_block.0)),
        "turn 3 digest must not repeat already-seen block ID {}",
        ok_block.0
    );
}

fn private_messages(messages: &[Message]) -> Vec<String> {
    let mut out = Vec::new();
    for msg in messages {
        if msg.role == Role::User {
            for part in &msg.content {
                if let ContentPart::Text(t) = part {
                    out.push(t.clone());
                }
            }
        }
    }
    out
}
