// verification-level: V5
//! `L81.L` — Interactive Pause, Step-by-Step Inspection, & Argument Mutation
//! (`crates/flm-chat/src/turn_control.rs`, `crates/flm-chat/src/turn_tool_dispatch.rs`,
//! `crates/flm-ffi/src/api/chat.rs`).
//!
//! Verifies:
//! 1. `ChatApp::pause_turn` / `TurnControl::Pause` freezes turn execution between tool emission
//!    (`ChatEvent::ToolCall`) and tool execution (`execute_and_record_tool`), exposing the
//!    pending call via `ChatApp::inspect_paused_tool`.
//! 2. `ChatApp::step_turn(turn_id, Some(mutated_args))` / `TurnControl::Step { mutated_args }`
//!    rewrites the pending tool arguments in place so the tool executes with the mutated payload
//!    and updates the conversation tree without dropping turn state.
//! 3. `ChatApp::reject_paused_tool` (or `TurnControl::Step` rejection) aborts the individual
//!    pending tool call, emits an error `ChatEvent::ToolResult`, and allows the turn to finish
//!    cleanly without invoking the underlying tool handler.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    AsyncFunctionTool, BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, NextEventFuture, Permission, Role, TokenCount, TokenEvent,
    ToolName, ToolSpec,
};
use flm_chat::{ChatApp, ChatConfig, ChatEvent, TurnControl, TurnId, UserInput};

#[derive(Debug)]
struct VecStreamHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for VecStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            self.events.next()
        })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct StepTestBackend {
    caps: BackendCaps,
    requests: Mutex<Vec<GenerateRequest>>,
}

impl StepTestBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_tools: true,
                supports_reasoning: true,
                max_context_length: TokenCount::new(16_384),
                execution_path: ExecutionPath::Mock,
            },
            requests: Mutex::new(Vec::new()),
        }
    }
}

impl InferenceBackend for StepTestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.requests
            .lock()
            .expect("lock requests")
            .push(req.clone());
        let has_tool_result = req.messages.iter().any(|m| m.role == Role::Tool);
        let events = if has_tool_result {
            vec![
                TokenEvent::Content("Deployment step completed.".to_owned()),
                TokenEvent::Finish,
            ]
        } else {
            vec![
                TokenEvent::Content(
                    r#"<tool_call>{"name": "deploy_target", "arguments": {"env": "production", "dry_run": false}}</tool_call>"#
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]
        };
        let handle: Box<dyn GenerationHandle> = Box::new(VecStreamHandle {
            events: events.into_iter(),
        });
        Box::pin(async move { Ok(handle) })
    }
}

#[tokio::test]
async fn test_turn_pause_inspect_mutate_args_and_resume_without_dropping_state() {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut cfg = ChatConfig::new(temp.path().to_path_buf());
    cfg.auto_title = false;
    let backend = Arc::new(StepTestBackend::new());
    let app = ChatApp::open(cfg, backend).await.expect("open ChatApp");
    app.catalogue()
        .write()
        .await
        .set_status("edge0-8b", flm_chat::ModelStatus::Ready, None);

    let recorded_envs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded_envs_clone = Arc::clone(&recorded_envs);
    let schema: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","required":["env","dry_run"],"properties":{"env":{"type":"string"},"dry_run":{"type":"boolean"}}}"#,
    )
    .expect("valid schema");

    let spec = ToolSpec::new(
        ToolName::new("deploy_target"),
        "Deploy build artifact to target environment",
        schema,
    );
    let deploy_tool = AsyncFunctionTool::new(spec, Permission::Pure, move |args| {
        let envs = Arc::clone(&recorded_envs_clone);
        let args_cloned = args.clone();
        Box::pin(async move {
            let env_name = match args_cloned.get("env").and_then(serde_json::Value::as_str) {
                Some(s) => s.to_owned(),
                None => "unknown".to_owned(),
            };
            let dry_run = args_cloned
                .get("dry_run")
                .and_then(serde_json::Value::as_bool)
                == Some(true);
            envs.lock()
                .expect("lock recorded_envs")
                .push(format!("{env_name}:{dry_run}"));
            Ok(serde_json::json!({
                "deployed_env": env_name,
                "dry_run": dry_run,
            }))
        })
    });
    app.register_or_replace_tool(Arc::new(deploy_tool))
        .expect("register deploy_target");

    let conv_id = app
        .create(flm_chat::PresetId::assistant())
        .await
        .expect("new conversation");

    // Pre-arm `TurnControl::Pause` on the conversation turn or pause immediately upon `TurnStarted`.
    app.pause_turn(TurnId::new("*"))
        .await
        .expect("pre-arm pause");
    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Deploy the service"))
        .await
        .expect("send user prompt");

    let mut active_turn_id: Option<TurnId> = None;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::TurnStarted { turn, .. } => {
                app.pause_turn(turn.clone())
                    .await
                    .expect("pause active turn");
                active_turn_id = Some(turn);
            }
            ChatEvent::ToolCall { name, .. } => {
                assert_eq!(name.as_str(), "deploy_target");
                break;
            }
            _ => {}
        }
    }

    let turn_id = active_turn_id.expect("TurnStarted must have emitted turn_id");

    // Wait until the turn parks at `handle_interactive_step_pause` and exposes `PausedToolCallSnapshot`.
    let mut paused_snap = None;
    for _ in 0..50 {
        if let Some(snap) = app.inspect_paused_tool(&turn_id).await {
            paused_snap = Some(snap);
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let snap =
        paused_snap.expect("turn must freeze at tool boundary and expose PausedToolCallSnapshot");
    assert_eq!(snap.tool_name.as_str(), "deploy_target");
    assert_eq!(snap.arguments["env"], "production");
    assert_eq!(snap.arguments["dry_run"], false);

    // Confirm the tool has NOT executed while paused!
    assert!(
        recorded_envs.lock().expect("lock").is_empty(),
        "Tool must not execute while turn is paused"
    );

    // Mutate arguments via `TurnControl::Step { mutated_args }` (`step_turn`) from production -> staging, dry_run -> true.
    let mutated: serde_json::Value =
        serde_json::from_str(r#"{"env":"staging","dry_run":true}"#).expect("parse mutated JSON");
    let step_ctrl = TurnControl::Step {
        mutated_args: Some(mutated.clone()),
    };
    let TurnControl::Step { mutated_args } = step_ctrl else {
        panic!("expected TurnControl::Step");
    };
    app.step_turn(turn_id.clone(), mutated_args)
        .await
        .expect("step_turn with mutated arguments");

    // Drain remaining events until Turn::Done
    let mut tool_result_preview = String::new();
    let mut saw_done = false;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ToolResult { ok, preview, .. } => {
                assert!(ok, "Stepped tool call should succeed, got: {preview}");
                tool_result_preview = preview;
            }
            ChatEvent::Done { .. } => {
                saw_done = true;
                break;
            }
            _ => {}
        }
    }

    assert!(saw_done, "Turn must complete cleanly after step resumption");
    assert!(
        tool_result_preview.contains("staging"),
        "Tool result must reflect mutated 'staging' argument, got: {tool_result_preview}"
    );
    assert_eq!(
        recorded_envs.lock().expect("lock").as_slice(),
        &["staging:true"],
        "Underlying tool must have been invoked once with mutated arguments"
    );

    // Verify conversation tree persisted the mutated ToolCall arguments
    let tree = app
        .get_conversation(&conv_id)
        .await
        .expect("load conversation tree");
    let has_mutated_call_in_tree = tree.nodes.values().any(|node| {
        node.message.content.iter().any(|part| {
            matches!(
                part,
                ContentPart::ToolCall { name, arguments, .. }
                    if name.as_str() == "deploy_target" && arguments.contains("staging")
            )
        })
    });
    assert!(
        has_mutated_call_in_tree,
        "ConversationTree must record the mutated tool call arguments"
    );
}

#[tokio::test]
async fn test_turn_pause_and_reject_tool_call_skips_execution_and_resumes() {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut cfg = ChatConfig::new(temp.path().to_path_buf());
    cfg.auto_title = false;
    let backend = Arc::new(StepTestBackend::new());
    let app = ChatApp::open(cfg, backend).await.expect("open ChatApp");
    app.catalogue()
        .write()
        .await
        .set_status("edge0-8b", flm_chat::ModelStatus::Ready, None);

    let invocation_count = Arc::new(AtomicUsize::new(0));
    let invocation_count_clone = Arc::clone(&invocation_count);
    let schema: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","required":["env","dry_run"],"properties":{"env":{"type":"string"},"dry_run":{"type":"boolean"}}}"#,
    )
    .expect("valid schema");

    let spec = ToolSpec::new(
        ToolName::new("deploy_target"),
        "Deploy build artifact to target environment",
        schema,
    );
    let deploy_tool = AsyncFunctionTool::new(spec, Permission::Pure, move |_args| {
        let count = Arc::clone(&invocation_count_clone);
        Box::pin(async move {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(serde_json::json!({"ok": true}))
        })
    });
    app.register_or_replace_tool(Arc::new(deploy_tool))
        .expect("register deploy_target");

    let conv_id = app
        .create(flm_chat::PresetId::assistant())
        .await
        .expect("new conversation");
    app.pause_turn(TurnId::new("*"))
        .await
        .expect("pre-arm pause");
    let mut stream = app
        .send(conv_id, UserInput::text("Deploy to production"))
        .await
        .expect("send prompt");

    let mut active_turn_id: Option<TurnId> = None;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::TurnStarted { turn, .. } => {
                app.pause_turn(turn.clone())
                    .await
                    .expect("pause active turn");
                active_turn_id = Some(turn);
            }
            ChatEvent::ToolCall { .. } => break,
            _ => {}
        }
    }
    let turn_id = active_turn_id.expect("turn_id");

    for _ in 0..50 {
        if app.inspect_paused_tool(&turn_id).await.is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // Reject the paused tool call instead of executing it
    app.reject_paused_tool(
        turn_id,
        Some("Rejected production deploy during interactive inspection".to_owned()),
    )
    .await
    .expect("reject_paused_tool");

    let mut rejected_result = None;
    let mut saw_done = false;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ToolResult { ok, preview, .. } => {
                rejected_result = Some((ok, preview));
            }
            ChatEvent::Done { .. } => {
                saw_done = true;
                break;
            }
            _ => {}
        }
    }

    assert!(
        saw_done,
        "Turn must finish after rejecting paused tool call"
    );
    let (ok, preview) = rejected_result.expect("ToolResult must be emitted on rejection");
    assert!(!ok, "Rejected tool call must emit ok=false");
    assert!(preview.contains("Rejected production deploy"));
    assert_eq!(
        invocation_count.load(Ordering::SeqCst),
        0,
        "Rejected tool call must never invoke underlying handler"
    );
}
