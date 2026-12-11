// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L75.F.1`: CLI control loop (`drive_interactive_turn_control`)
//! driving tool-scoped vs turn-scoped Ctrl-C (`Cancel(CancelScope::ToolCall { call_id })`
//! vs `Cancel(CancelScope::Turn)` and second Ctrl-C within `2 s` exit), mid-turn `/steer`,
//! `/queue`, `/term`, `/attach`, and interactive `[y]es / [n]o / [a]lways:` approval resolution.
#![cfg(test)]

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use flm_agent::{
    AsyncFunctionTool, BackendCaps, ContentPart, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, TokenCount, TokenEvent, ToolCallId, ToolName,
    ToolSpec,
};
use flm_chat::{
    ApprovalDecision, ApprovalId, ChatApp, ChatConfig, ChatEvent, DEFAULT_MODEL_NAME, ModelStatus,
    PresetId, UserInput,
};
use flm_cli::cmd::{
    CancelScope, CliControlMessage, TurnDriveOutcome, apply_cli_control,
    drive_interactive_turn_control,
};

#[tokio::test]
async fn test_cli_control_tool_vs_turn_ctrl_c_steer_and_approvals() {
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(32);
    let (stdin_tx, stdin_rx) = tokio::sync::mpsc::channel(32);
    let (ctrl_c_tx, ctrl_c_rx) = tokio::sync::mpsc::channel(32);
    let (control_tx, mut control_rx) = tokio::sync::mpsc::channel(32);

    let driver_handle = tokio::spawn(async move {
        drive_interactive_turn_control(event_rx, stdin_rx, ctrl_c_rx, control_tx).await
    });

    // 1. Tool call starts -> Ctrl-C while tool call is running must send Cancel(CancelScope::ToolCall { call_id })
    let tool_call_id = ToolCallId::new("call_shell_99");
    event_tx
        .send(ChatEvent::ToolCall {
            id: tool_call_id.clone(),
            name: ToolName::new("shell"),
            args_delta: r#"{"command":"sleep 30"}"#.to_owned(),
        })
        .await
        .expect("send ToolCall event");
    tokio::task::yield_now().await;

    ctrl_c_tx
        .send(())
        .await
        .expect("send first Ctrl-C during active tool call");
    let msg1 = control_rx
        .recv()
        .await
        .expect("receive first control message");
    assert_eq!(
        msg1,
        CliControlMessage::Cancel(CancelScope::ToolCall {
            call_id: tool_call_id
        }),
        "Ctrl-C during an active tool call must emit Cancel(CancelScope::ToolCall)"
    );

    // 2. Interactive approval request -> renders '[y]es / [n]o / [a]lways:' and resolves via stdin 'y'
    let approval_id = ApprovalId::new("appr_777");
    event_tx
        .send(ChatEvent::ApprovalRequest {
            id: approval_id.clone(),
            tool: ToolName::new("shell"),
            args: serde_json::json!({"command": "echo ok"}),
            permission: Permission::Dangerous,
            config_preview: None,
        })
        .await
        .expect("send ApprovalRequest");
    tokio::task::yield_now().await;

    stdin_tx
        .send("y\n".to_owned())
        .await
        .expect("send 'y' approval answer");
    let msg2 = control_rx
        .recv()
        .await
        .expect("receive ResolveApproval control message");
    assert_eq!(
        msg2,
        CliControlMessage::ResolveApproval {
            approval_id,
            decision: ApprovalDecision::AllowOnce,
        },
        "Answering 'y' to ApprovalRequest must emit ResolveApproval with AllowOnce"
    );

    // 3. Mid-turn /steer, /queue, /term, /attach while streaming tokens
    stdin_tx
        .send("/steer Focus on memory safety\n".to_owned())
        .await
        .expect("send /steer");
    let msg3 = control_rx.recv().await.expect("receive Steer");
    assert_eq!(
        msg3,
        CliControlMessage::Steer {
            message: "Focus on memory safety".to_owned()
        }
    );

    stdin_tx
        .send("/queue Run unit tests next\n".to_owned())
        .await
        .expect("send /queue");
    let msg4 = control_rx.recv().await.expect("receive Queue");
    assert_eq!(
        msg4,
        CliControlMessage::Queue {
            message: "Run unit tests next".to_owned()
        }
    );

    stdin_tx
        .send("/term term_01\n".to_owned())
        .await
        .expect("send /term");
    let msg5 = control_rx.recv().await.expect("receive Term");
    assert_eq!(
        msg5,
        CliControlMessage::Term {
            id: "term_01".to_owned()
        }
    );

    stdin_tx
        .send("/attach task_01\n".to_owned())
        .await
        .expect("send /attach");
    let msg6 = control_rx.recv().await.expect("receive Attach");
    assert_eq!(
        msg6,
        CliControlMessage::Attach {
            id: "task_01".to_owned()
        }
    );

    // Finish the turn cleanly and verify rendered approval prompt
    drop(event_tx);

    let (outcome, prompts) = driver_handle.await.expect("driver task should join");
    assert_eq!(outcome, TurnDriveOutcome::Completed);
    assert_eq!(prompts.len(), 1);
    assert!(
        prompts[0].contains("[y]es / [n]o / [a]lways:"),
        "Approval prompt must include '[y]es / [n]o / [a]lways:', got: {}",
        prompts[0]
    );
}

#[tokio::test]
async fn test_cli_control_turn_scoped_ctrl_c_and_second_ctrl_c_within_2s_exits() {
    let (event_tx, event_rx) = tokio::sync::mpsc::channel(32);
    let (_stdin_tx, stdin_rx) = tokio::sync::mpsc::channel(32);
    let (ctrl_c_tx, ctrl_c_rx) = tokio::sync::mpsc::channel(32);
    let (control_tx, mut control_rx) = tokio::sync::mpsc::channel(32);

    let driver_handle = tokio::spawn(async move {
        drive_interactive_turn_control(event_rx, stdin_rx, ctrl_c_rx, control_tx).await
    });

    // Stream tokens (no active tool call)
    event_tx
        .send(ChatEvent::Delta {
            text: "Streaming assistant response...".to_owned(),
        })
        .await
        .expect("send Delta");
    tokio::task::yield_now().await;

    // First Ctrl-C while streaming tokens -> Cancel(CancelScope::Turn)
    ctrl_c_tx.send(()).await.expect("send first Ctrl-C");
    let msg1 = control_rx.recv().await.expect("receive Turn cancel");
    assert_eq!(msg1, CliControlMessage::Cancel(CancelScope::Turn));

    // Second Ctrl-C within 2 seconds -> ExitRequested
    ctrl_c_tx
        .send(())
        .await
        .expect("send second Ctrl-C within 2s");
    let (outcome, _) = driver_handle.await.expect("driver task should join");
    assert_eq!(outcome, TurnDriveOutcome::ExitRequested);
}

#[derive(Debug, Clone)]
struct TranscriptEngine {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
    requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl TranscriptEngine {
    fn new(responses: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(responses)),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn recorded_requests(&self) -> Vec<GenerateRequest> {
        self.requests
            .lock()
            .map_or_else(|p| p.into_inner().clone(), |g| g.clone())
    }
}

#[derive(Debug)]
struct TranscriptHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for TranscriptHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            self.events.next()
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::SeqCst);
    }
}

impl InferenceBackend for TranscriptEngine {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(req);
        let mut guard = self
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let events = if guard.is_empty() {
            vec![
                TokenEvent::Content("Final response.".to_owned()),
                TokenEvent::Finish,
            ]
        } else {
            guard.remove(0)
        };
        drop(guard);
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(TranscriptHandle {
                events: events.into_iter(),
                aborted: Arc::new(AtomicBool::new(false)),
            });
            Ok(handle)
        })
    }
}

fn flatten_request_transcript(req: &GenerateRequest) -> String {
    let mut out = String::new();
    for msg in &req.messages {
        for part in &msg.content {
            match part {
                ContentPart::Text(t) => {
                    out.push_str(t);
                    out.push(' ');
                }
                ContentPart::Reasoning(r) => {
                    out.push_str(r);
                    out.push(' ');
                }
                ContentPart::ToolResult { output, .. } => {
                    out.push_str(output);
                    out.push(' ');
                }
                ContentPart::ToolCall {
                    name, arguments, ..
                } => {
                    out.push_str(name);
                    out.push(' ');
                    out.push_str(arguments);
                    out.push(' ');
                }
            }
        }
    }
    out
}

#[tokio::test]
async fn test_cli_control_steer_directive_reaches_step_2_transcript()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let engine = Arc::new(TranscriptEngine::new(vec![
        vec![
            TokenEvent::Content(
                r#"<tool_call>{"name": "slow_task", "arguments": {}}</tool_call>"#.to_owned(),
            ),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Step 2 response.".to_owned()),
            TokenEvent::Finish,
        ],
    ]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine.clone();
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let slow_task = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("slow_task"),
            "Sleeps 200ms.",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
        Permission::Pure,
        |_args| {
            Box::pin(async move {
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                Ok(serde_json::json!({ "status": "completed" }))
            })
        },
    );
    app.register_tool(Arc::new(slow_task))?;

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Run slow_task."))
        .await?;

    let (event_tx, event_rx) = tokio::sync::mpsc::channel(32);
    let (stdin_tx, stdin_rx) = tokio::sync::mpsc::channel(32);
    let (ctrl_c_tx, ctrl_c_rx) = tokio::sync::mpsc::channel(32);
    let (control_tx, mut control_rx) = tokio::sync::mpsc::channel(32);

    let driver_handle = tokio::spawn(async move {
        drive_interactive_turn_control(event_rx, stdin_rx, ctrl_c_rx, control_tx).await
    });

    let app_clone = app.clone();
    let conv_id_clone = conv_id.clone();
    let bridge_handle = tokio::spawn(async move {
        let turn_id = None;
        while let Some(msg) = control_rx.recv().await {
            if let Err(e) =
                apply_cli_control(&app_clone, &conv_id_clone, turn_id.as_ref(), msg).await
            {
                tracing::warn!("apply_cli_control failed: {e}");
            }
        }
    });

    let mut steered = false;
    while let Some(ev) = stream.next().await {
        if let Err(e) = event_tx.send(ev.clone()).await {
            tracing::debug!("event_tx send closed: {e}");
        }
        if matches!(ev, ChatEvent::ToolCall { .. }) && !steered {
            steered = true;
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            stdin_tx
                .send("/steer Focus on memory safety\n".to_owned())
                .await
                .expect("send /steer via stdin");
        }
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    drop(event_tx);
    drop(stdin_tx);
    drop(ctrl_c_tx);
    let (outcome, _) = driver_handle.await.expect("driver joins");
    assert_eq!(outcome, TurnDriveOutcome::Completed);
    bridge_handle.abort();

    let requests = engine.recorded_requests();
    assert_eq!(
        requests.len(),
        2,
        "turn must advance to step 2 after tool execution"
    );
    let step2_transcript = flatten_request_transcript(&requests[1]);
    assert!(
        step2_transcript.contains("Focus on memory safety"),
        "step 2 transcript must include the /steer text, got: {step2_transcript}"
    );

    Ok(())
}

#[tokio::test]
async fn test_cli_chat_subagent_supervision_ongoing_dashboard_and_mode_controls()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let engine = Arc::new(TranscriptEngine::new(Vec::new()));
    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine;
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    let conv_id = app.create(PresetId::assistant()).await?;

    let ws_ctx =
        flm_agent::SharedWorkspaceContext::new(flm_agent::WorkspaceContext::new(temp_dir.path())?);

    exercise_subagent_supervision(&app, &conv_id, &ws_ctx).await?;
    exercise_mode_and_settings(&app, &conv_id, &ws_ctx).await?;

    Ok(())
}

async fn exercise_subagent_supervision(
    app: &ChatApp,
    conv_id: &flm_chat::ConversationId,
    ws_ctx: &flm_agent::SharedWorkspaceContext,
) -> Result<(), Box<dyn std::error::Error>> {
    // 1. Spawn two subagents in ChatApp's live SubagentSupervisor and record telemetry.
    {
        let tools_reg = app.tools();
        let sup = &tools_reg.execution_context().subagent_supervisor;
        let (_tok1, _id1) = sup.spawn_subagent_run(
            "sub-research-win",
            conv_id.as_str(),
            "Windows Sandbox Researcher",
            "flash",
        );
        sup.record_step("sub-research-win", 3, Some("shell".to_owned()));
        sup.record_tokens_generated("sub-research-win", 512);
        sup.update_live_delta("sub-research-win", "Auditing Job Objects");

        let (_tok2, _id2) = sup.spawn_subagent_run(
            "sub-verify-ui",
            conv_id.as_str(),
            "UI Verification Agent",
            "pro",
        );
        sup.record_step("sub-verify-ui", 1, Some("view_file".to_owned()));
        sup.record_tokens_generated("sub-verify-ui", 128);
    }

    // 2. Verify `/dashboard` renders `[Live Subagents & Swarm Tree]` with both subagents.
    let dashboard_out = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/dashboard",
        ws_ctx,
    )
    .await?
    .expect("dashboard output");
    assert!(
        dashboard_out.contains("[Live Subagents & Swarm Tree]"),
        "dashboard must render Live Subagents section, got:\n{dashboard_out}"
    );
    assert!(
        dashboard_out.contains("Windows Sandbox Researcher")
            && dashboard_out.contains("Auditing Job Objects")
            && dashboard_out.contains("UI Verification Agent"),
        "dashboard must include both subagents and their live preview, got:\n{dashboard_out}"
    );

    // 3. Verify `/ongoing` (and `/subagents`) lists all ongoing subagents, tasks, and controls.
    let ongoing_out = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app, conv_id, "/ongoing", ws_ctx,
    )
    .await?
    .expect("ongoing output");
    assert!(
        ongoing_out.contains("Ongoing Agentic Activity (2 subagent(s)")
            && ongoing_out.contains("Windows Sandbox Researcher")
            && ongoing_out.contains("last_tool=shell"),
        "/ongoing must report both subagents and their tool state, got:\n{ongoing_out}"
    );

    // 4. Steer subagent via `/subagent steer`, `/steer <id>`, and `/msg <id>`.
    let steer1 = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/subagent steer sub-research-win Check AppContainer ACLs",
        ws_ctx,
    )
    .await?
    .expect("steer1");
    assert!(steer1.contains("Steered subagent `sub-research-win`"));

    let steer2 = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/steer sub-research-win Verify UNC path canonicalization",
        ws_ctx,
    )
    .await?
    .expect("steer2");
    assert!(steer2.contains("Steered subagent `sub-research-win`"));

    let msg_out = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/msg sub-research-win Report findings when done",
        ws_ctx,
    )
    .await?
    .expect("msg_out");
    assert!(msg_out.contains("Sent message to subagent `sub-research-win`"));

    // 5. Inspect subagent via `/inspect sub-research-win` and verify queued notes & log tail.
    let inspect_out = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/inspect sub-research-win",
        ws_ctx,
    )
    .await?
    .expect("inspect_out");
    assert!(
        inspect_out.contains("Windows Sandbox Researcher")
            && inspect_out.contains("Queued Steer Notes (3)")
            && inspect_out.contains("Check AppContainer ACLs")
            && inspect_out.contains("Verify UNC path canonicalization")
            && inspect_out.contains("Report findings when done"),
        "/inspect must show queued steering notes and log tail, got:\n{inspect_out}"
    );

    // 6. Pause and resume subagent via `/subagent pause` and `/subagent resume`.
    let pause_out = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/subagent pause sub-research-win",
        ws_ctx,
    )
    .await?
    .expect("pause_out");
    assert!(pause_out.contains("Paused subagent `sub-research-win`"));

    let inspect_paused = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/inspect sub-research-win",
        ws_ctx,
    )
    .await?
    .expect("inspect_paused");
    assert!(
        inspect_paused.contains("State: paused"),
        "paused subagent must report State: paused, got:\n{inspect_paused}"
    );

    let resume_out = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/subagent resume sub-research-win",
        ws_ctx,
    )
    .await?
    .expect("resume_out");
    assert!(resume_out.contains("Resumed subagent `sub-research-win`"));

    let inspect_resumed = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/inspect sub-research-win",
        ws_ctx,
    )
    .await?
    .expect("inspect_resumed");
    assert!(
        inspect_resumed.contains("State: running"),
        "resumed subagent must report State: running, got:\n{inspect_resumed}"
    );

    // 7. Stop/kill subagent via `/kill sub-verify-ui` and verify state transitions to `cancelled`.
    let kill_out = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/kill sub-verify-ui",
        ws_ctx,
    )
    .await?
    .expect("kill_out");
    assert!(kill_out.contains("Stopped subagent `sub-verify-ui`"));

    let inspect_killed = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/inspect sub-verify-ui",
        ws_ctx,
    )
    .await?
    .expect("inspect_killed");
    assert!(
        inspect_killed.contains("State: cancelled"),
        "killed subagent must report State: cancelled, got:\n{inspect_killed}"
    );

    Ok(())
}

async fn exercise_mode_and_settings(
    app: &ChatApp,
    conv_id: &flm_chat::ConversationId,
    ws_ctx: &flm_agent::SharedWorkspaceContext,
) -> Result<(), Box<dyn std::error::Error>> {
    // 8. Change execution mode and policy dynamically via `/mode` and `/policy`.
    let mode_plan = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/mode plan",
        ws_ctx,
    )
    .await?
    .expect("mode_plan");
    assert!(
        mode_plan.contains("Plan") && mode_plan.contains("PlanReadOnly"),
        "expected mode_plan to contain Plan and PlanReadOnly, got: {mode_plan}"
    );

    let mode_auto = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/mode auto",
        ws_ctx,
    )
    .await?
    .expect("mode_auto");
    assert!(mode_auto.contains("auto"));

    let policy_std = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/policy standard",
        ws_ctx,
    )
    .await?
    .expect("policy_std");
    assert!(policy_std.contains("standard"));

    // 9. Verify model inspection and model switching (`/models`, `/model`, `/model <id>`, `/set model <id>`).
    let models_list = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app, conv_id, "/models", ws_ctx,
    )
    .await?
    .expect("models_list");
    assert!(
        models_list.contains("Active model:") && models_list.contains("Available models:"),
        "/models must display active and available models, got:\n{models_list}"
    );

    let model_switch = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/model edge-8b-instruct",
        ws_ctx,
    )
    .await?
    .expect("model_switch");
    assert!(
        model_switch.contains("Switched active model to `edge-8b-instruct`"),
        "/model <id> must switch active model, got:\n{model_switch}"
    );

    let get_model = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/get model",
        ws_ctx,
    )
    .await?
    .expect("get_model");
    assert_eq!(get_model, "model = edge-8b-instruct");

    // 10. Verify `/set`, `/get`, and `/settings` for temperature, top_p, max_tokens, max_steps, thinking, noise, system_prompt, and tools.
    let set_temp = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/set temperature 0.15",
        ws_ctx,
    )
    .await?
    .expect("set_temp");
    assert!(set_temp.contains("Updated temperature = 0.15"));

    let set_top_p = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/set top_p 0.85",
        ws_ctx,
    )
    .await?
    .expect("set_top_p");
    assert!(set_top_p.contains("Updated top_p = 0.85"));

    let set_max_tokens = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/set max_tokens 16384",
        ws_ctx,
    )
    .await?
    .expect("set_max_tokens");
    assert!(set_max_tokens.contains("Updated max_tokens = 16384"));

    let set_max_steps = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/set max_steps 32",
        ws_ctx,
    )
    .await?
    .expect("set_max_steps");
    assert!(set_max_steps.contains("Updated max_steps = 32"));

    let set_think = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/set thinking compact",
        ws_ctx,
    )
    .await?
    .expect("set_think");
    assert!(set_think.contains("Compact"));

    let set_noise = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/set noise verbose",
        ws_ctx,
    )
    .await?
    .expect("set_noise");
    assert!(set_noise.contains("Verbose"));

    let set_sys = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/set system_prompt You are a Windows kernel and Rust systems expert.",
        ws_ctx,
    )
    .await?
    .expect("set_sys");
    assert!(set_sys.contains("Windows kernel and Rust systems expert"));

    let set_tool = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/set tool.shell true",
        ws_ctx,
    )
    .await?
    .expect("set_tool");
    assert!(set_tool.contains("Updated tool `shell` enabled = true"));

    let settings_overview = flm_cli::cmd::tui_dashboard::dispatch_chat_app_slash_command(
        app,
        conv_id,
        "/settings",
        ws_ctx,
    )
    .await?
    .expect("settings_overview");
    assert!(
        settings_overview.contains("=== Session & Engine Settings ===")
            && settings_overview.contains("model            = edge-8b-instruct")
            && settings_overview.contains("temperature      = 0.15")
            && settings_overview.contains("top_p            = 0.85")
            && settings_overview.contains("max_tokens       = 16384")
            && settings_overview.contains("max_steps        = 32")
            && settings_overview.contains("thinking_mode    = Compact (enabled=true)")
            && settings_overview.contains("tool_noise       = Verbose")
            && settings_overview.contains("Windows kernel and Rust systems expert"),
        "/settings must reflect all updated settings, got:\n{settings_overview}"
    );

    // 11. Verify `handle_slash_command` in `flm-cli::cmd::chat` returns `true` for `/ongoing`, `/subagents`, `/models`, `/settings`, and `/set`.
    assert!(flm_cli::cmd::chat::handle_slash_command(app, conv_id, "/ongoing").await);
    assert!(flm_cli::cmd::chat::handle_slash_command(app, conv_id, "/subagents").await);
    assert!(flm_cli::cmd::chat::handle_slash_command(app, conv_id, "/models").await);
    assert!(flm_cli::cmd::chat::handle_slash_command(app, conv_id, "/settings").await);
    assert!(flm_cli::cmd::chat::handle_slash_command(app, conv_id, "/set noise compact").await);

    Ok(())
}

#[tokio::test]
async fn test_cli_control_pause_resume_stop_and_queue_drain()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let engine = Arc::new(TranscriptEngine::new(vec![
        vec![
            TokenEvent::Content("First turn reply.".to_owned()),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Queued follow-up reply.".to_owned()),
            TokenEvent::Finish,
        ],
    ]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine;
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    let conv_id = app.create(PresetId::assistant()).await?;

    let (event_tx, event_rx) = tokio::sync::mpsc::channel(32);
    let (stdin_tx, stdin_rx) = tokio::sync::mpsc::channel(32);
    let (_ctrl_c_tx, ctrl_c_rx) = tokio::sync::mpsc::channel(32);
    let (control_tx, mut control_rx) = tokio::sync::mpsc::channel(32);

    let driver_handle = tokio::spawn(async move {
        drive_interactive_turn_control(event_rx, stdin_rx, ctrl_c_rx, control_tx).await
    });

    // Send /pause, /resume, /step, /queue <msg>, and /stop via stdin during an active turn
    stdin_tx.send("/pause\n".to_owned()).await?;
    assert_eq!(control_rx.recv().await, Some(CliControlMessage::Pause));

    stdin_tx.send("/resume\n".to_owned()).await?;
    assert_eq!(control_rx.recv().await, Some(CliControlMessage::Resume));

    stdin_tx.send("/step\n".to_owned()).await?;
    assert_eq!(control_rx.recv().await, Some(CliControlMessage::Resume));

    let queued_msg = CliControlMessage::Queue {
        message: "Queued CLI prompt 1".to_owned(),
    };
    stdin_tx
        .send("/queue Queued CLI prompt 1\n".to_owned())
        .await?;
    let recv_queue = control_rx.recv().await.expect("receive Queue control");
    assert_eq!(recv_queue, queued_msg);
    apply_cli_control(&app, &conv_id, None, recv_queue).await?;

    let queued_msg_2 = CliControlMessage::Queue {
        message: "Queued CLI prompt 2".to_owned(),
    };
    stdin_tx
        .send("/queue Queued CLI prompt 2\n".to_owned())
        .await?;
    let recv_queue_2 = control_rx.recv().await.expect("receive Queue 2 control");
    assert_eq!(recv_queue_2, queued_msg_2);
    apply_cli_control(&app, &conv_id, None, recv_queue_2).await?;

    stdin_tx.send("/stop\n".to_owned()).await?;
    assert_eq!(
        control_rx.recv().await,
        Some(CliControlMessage::Cancel(CancelScope::Turn))
    );

    drop(event_tx);
    let (outcome, _) = driver_handle.await?;
    assert_eq!(outcome, TurnDriveOutcome::Stopped);

    // Verify both queued messages were persisted to the conversation's TurnQueueController
    let queue_ctrl = app.get_queue(&conv_id).await;
    assert_eq!(queue_ctrl.items.len(), 2);
    assert_eq!(queue_ctrl.items[0].prompt_text, "Queued CLI prompt 1");
    assert_eq!(queue_ctrl.items[1].prompt_text, "Queued CLI prompt 2");

    // Drain the queued items into the same conversation context:
    // Popping the head item and starting a turn stream automatically drains any remaining
    // active queued items in `app.queues` upon turn completion (`turn_exec.rs`).
    let head = app
        .get_queue(&conv_id)
        .await
        .items
        .first()
        .expect("queued item exists")
        .clone();
    assert_eq!(head.prompt_text, "Queued CLI prompt 1");
    let popped = app.remove_queued_message(&conv_id, &head.queue_id).await;
    assert!(popped.is_some());

    let mut turn_stream = app
        .send(conv_id.clone(), UserInput::text(head.prompt_text))
        .await?;
    let mut combined_out = String::new();
    while let Some(ev) = turn_stream.next().await {
        if let ChatEvent::Delta { text } = ev {
            combined_out.push_str(&text);
        }
    }
    assert!(combined_out.contains("First turn reply."));

    for _ in 0..100 {
        let msgs = app.load_messages_page(&conv_id, None, 50).await?.messages;
        let last_has_content = match msgs.get(3) {
            Some(m) => !m.content.is_empty(),
            None => false,
        };
        if msgs.len() >= 4 && last_has_content && app.get_queue(&conv_id).await.items.is_empty() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    assert_eq!(app.get_queue(&conv_id).await.items.len(), 0);
    let persisted = app.load_messages_page(&conv_id, None, 50).await?.messages;
    assert_eq!(persisted.len(), 4);
    let combined_text: String = persisted
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|p| match p {
            ContentPart::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(combined_text.contains("Queued CLI prompt 1"));
    assert!(combined_text.contains("First turn reply."));
    assert!(combined_text.contains("Queued CLI prompt 2"));
    assert!(combined_text.contains("Queued follow-up reply."));
    Ok(())
}
