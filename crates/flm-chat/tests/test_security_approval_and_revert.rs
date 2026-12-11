// verification-level: V5
//! Integration tests for turn-scoped pre-pause approval isolation (`L85.C.1`)
//! and `revert_change_set` file/hunk inversion (`L85.C.2`).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{CancellationToken, ParsedToolCall, Permission, ToolCallId, TurnTaint};
use flm_chat::{
    ApprovalDecision, ChatApp, ChatConfig, ChatEvent, ConversationId, ConversationTree,
    HeadlessNoopBackend, PresetId, TurnId,
    review::{
        ChangeReviewStatus, FileChangeSet, ProposedFileChange, RevertTarget, revert_change_set,
    },
    turn_control::TurnControl,
    turn_exec::{TurnContext, TurnGenState, TurnRuntimeState},
    turn_tool_dispatch::handle_interactive_approval,
    types::RunId,
};
use tokio::sync::mpsc;

#[tokio::test]
async fn test_pre_pausing_turn_a_does_not_auto_approve_ask_user_tools_in_turn_b() {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut cfg = ChatConfig::new(temp.path());
    cfg.workdir = temp.path().join("workspace");
    std::fs::create_dir_all(&cfg.workdir).expect("create workdir");

    let app = ChatApp::open(cfg, Arc::new(HeadlessNoopBackend::default()))
        .await
        .expect("open ChatApp");

    let turn_a = TurnId::new("turn_a_paused");
    let turn_b = TurnId::new("turn_b_concurrent");

    // Pre-pause Turn A ONLY
    app.inner()
        .pre_paused_turns
        .lock()
        .await
        .insert(turn_a.clone());

    let conv_b = ConversationId::new("conv_b");
    let tree_b = ConversationTree::new(conv_b.clone(), PresetId::assistant());
    let mut state_b = TurnRuntimeState {
        tree: tree_b,
        metrics: TurnGenState {
            turn_start_time: std::time::Instant::now(),
            first_token_time: None,
            prompt_tokens: 0,
            generated_tokens: 0,
            tool_invocations: 0,
            cancelled: false,
            accumulated_full_text: String::new(),
            all_steps_raw_text: String::new(),
            recorded_events: Vec::new(),
            step_limit_reached: false,
            malformed_streak: 0,
            interrupted_tool_call_repetition: None,
            served_by_direct_reply: false,
            direct_reply_timings: None,
            prefix_restore_reported: false,
            terminal_tool_executed: false,
            steered_mid_turn: false,
            termination_point: None,
            nerd_stats: None,
        },
        commit_buffer: None,
        resume_prefix_remaining: String::new(),
        step_tool_ids: None,
    };
    let (stream_tx, mut stream_rx) = mpsc::channel::<ChatEvent>(32);
    let (_ctrl_tx, mut ctrl_rx) = mpsc::channel::<TurnControl>(8);
    let cancel_token = CancellationToken::new();
    let mut turn_taint = TurnTaint::new();

    let ctx_b = TurnContext {
        app: app.inner(),
        conv_id: &conv_b,
        turn_id: &turn_b,
        run_id: None,
        stream_tx: &stream_tx,
    };

    let tool_call = ParsedToolCall {
        id: ToolCallId::new("call_ask_b"),
        name: "shell".to_owned(),
        arguments: serde_json::json!({ "command": "echo turn_b" }),
        arguments_raw: "{\"command\":\"echo turn_b\"}".to_owned(),
        index: 0,
        was_repaired: false,
    };

    // Spawn a task that waits for Turn B's ApprovalRequest event (proving Turn B was NOT auto-approved by Turn A's pre_pause!)
    // and then denies it so handle_interactive_approval completes deterministically.
    let app_inner = Arc::clone(app.inner());
    let responder = tokio::spawn(async move {
        let mut observed_approval_request = false;
        while let Some(ev) = stream_rx.recv().await {
            if let ChatEvent::ApprovalRequest { id, .. } = ev {
                observed_approval_request = true;
                let pending_opt = app_inner.pending_approvals.lock().await.remove(&id);
                if let Some(pending) = pending_opt {
                    pending
                        .tx
                        .send(ApprovalDecision::Deny)
                        .expect("send approval deny");
                }
                break;
            }
        }
        observed_approval_request
    });

    handle_interactive_approval(
        &ctx_b,
        &mut state_b,
        &tool_call,
        Permission::Dangerous,
        &mut turn_taint,
        &cancel_token,
        Some(&mut ctrl_rx),
    )
    .await;

    let requested_approval = responder.await.expect("join responder");
    assert!(
        requested_approval,
        "Turn B MUST emit ApprovalRequest and wait for user approval even when Turn A is in pre_paused_turns!"
    );
    assert!(
        app.inner().pre_paused_turns.lock().await.contains(&turn_a),
        "Turn A must remain in pre_paused_turns"
    );
}

#[test]
fn test_revert_change_set_inverts_all_file_and_hunk_targets() {
    let mut change_set = FileChangeSet::default();
    let turn_id = TurnId::new("turn_rev_1");
    let run_id = RunId::new("run_rev_1");

    let old_lib = "fn alpha() {
    let x = 1;
}

fn beta() {
    let y = 2;
}
";
    let new_lib = "fn alpha() {
    let x = 100;
}

fn beta() {
    let y = 200;
}
";

    change_set.insert(ProposedFileChange {
        change_id: "chg_lib".to_owned(),
        turn_id: turn_id.clone(),
        run_id: run_id.clone(),
        file_path: "src/lib.rs".to_owned(),
        old_content: Some(old_lib.to_owned()),
        new_content: new_lib.to_owned(),
        unified_diff: "@@ -1,3 +1,3 @@
 fn alpha() {
-    let x = 1;
+    let x = 100;
 }
@@ -5,3 +5,3 @@
 fn beta() {
-    let y = 2;
+    let y = 200;
 }"
        .to_owned(),
        status: ChangeReviewStatus::AppliedYolo,
    });

    change_set.insert(ProposedFileChange {
        change_id: "chg_main".to_owned(),
        turn_id,
        run_id,
        file_path: "src/main.rs".to_owned(),
        old_content: Some(
            "fn main() {}
"
            .to_owned(),
        ),
        new_content: "fn main() { println!(\"hi\"); }
"
        .to_owned(),
        unified_diff: "-fn main() {}
+fn main() { println!(\"hi\"); }"
            .to_owned(),
        status: ChangeReviewStatus::AppliedYolo,
    });

    // 1. RevertTarget::All swaps old_content and new_content across all files
    let reverted_all = revert_change_set(&change_set, RevertTarget::All);
    assert_eq!(reverted_all.len(), 2);
    assert_eq!(reverted_all[0].file_path, "src/lib.rs");
    assert_eq!(reverted_all[0].old_content.as_deref(), Some(new_lib));
    assert_eq!(reverted_all[0].new_content, old_lib);
    assert_eq!(reverted_all[1].file_path, "src/main.rs");
    assert_eq!(
        reverted_all[1].old_content.as_deref(),
        Some(
            "fn main() { println!(\"hi\"); }
"
        )
    );
    assert_eq!(
        reverted_all[1].new_content,
        "fn main() {}
"
    );

    // 2. RevertTarget::File inverts only the targeted file
    let reverted_file =
        revert_change_set(&change_set, RevertTarget::File("src/main.rs".to_owned()));
    assert_eq!(reverted_file.len(), 1);
    assert_eq!(reverted_file[0].file_path, "src/main.rs");
    assert_eq!(
        reverted_file[0].new_content,
        "fn main() {}
"
    );

    // 3. RevertTarget::Hunk inverts only hunk 0 (alpha: 100 -> 1) while preserving hunk 1 (beta: 200)
    let reverted_hunk_0 = revert_change_set(
        &change_set,
        RevertTarget::Hunk {
            file_path: "src/lib.rs".to_owned(),
            hunk_index: 0,
        },
    );
    assert_eq!(reverted_hunk_0.len(), 1);
    assert_eq!(reverted_hunk_0[0].old_content.as_deref(), Some(new_lib));
    assert_eq!(
        reverted_hunk_0[0].new_content,
        "fn alpha() {
    let x = 1;
}

fn beta() {
    let y = 200;
}
"
    );
}
