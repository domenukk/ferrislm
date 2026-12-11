// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for the shared interactive turn driver used by `flm chat` / `flm agent`:
//!
//! - [`ChatEvent::ApprovalRequest`], [`ChatEvent::ToolCall`] and [`ChatEvent::ToolResult`]
//!   render terminal one-liners / the approval prompt instead of being swallowed.
//! - An approval answered with `y` on the injected input reader is routed to
//!   [`ChatApp::respond_to_approval`], so the tool runs and the turn continues.
//! - The first interrupt (Ctrl-C) stops the active turn; the second requests session exit.
#![cfg(test)]

use std::{
    error::Error,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, GenerationHandle, InferenceBackend,
    NextEventFuture, Permission, TokenCount, TokenEvent,
};
use flm_chat::{
    ApprovalId, ChatApp, ChatConfig, ChatEvent, DEFAULT_MODEL_NAME, ModelStatus, PresetId,
    ToolCallId, ToolName, UserInput,
};
use flm_cli::cmd::{
    agent::{APPROVAL_HEADER, APPROVAL_PROMPT_SUFFIX},
    turn_driver::{
        InputLineFuture, RenderStyle, ToolNoiseMode, TurnDriveOutcome, TurnDriver, TurnToolTracker,
        render_event_text,
    },
};

const TEST_FILE_NAME: &str = "driver_probe.txt";
const TEST_FILE_CONTENT: &str = "driver probe content\n";
const EDITED_FILE_CONTENT: &str = "driver changed content\n";
const FINAL_TEXT: &str = "Edited the probe file.";
const ENDLESS_TOKEN: &str = "tok ";
/// Pause between tokens of the never-finishing backend.
const ENDLESS_TOKEN_INTERVAL: Duration = Duration::from_millis(5);
/// Delay before the synthetic Ctrl-C fires.
const INTERRUPT_DELAY: Duration = Duration::from_millis(100);
/// Upper bound for a driven turn to end after an interrupt.
const DRIVE_DEADLINE: Duration = Duration::from_mins(1);

#[derive(Debug)]
struct ScriptedHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for ScriptedHandle {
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

/// Emits one token every [`ENDLESS_TOKEN_INTERVAL`] until aborted.
#[derive(Debug)]
struct EndlessHandle {
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for EndlessHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            tokio::time::sleep(ENDLESS_TOKEN_INTERVAL).await;
            if self.aborted.load(Ordering::SeqCst) {
                None
            } else {
                Some(TokenEvent::Content(ENDLESS_TOKEN.to_owned()))
            }
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::SeqCst);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Script {
    /// Pop scripted responses; fall back to `FINAL_TEXT` when exhausted.
    Scripted,
    /// Stream tokens forever until aborted.
    Endless,
}

#[derive(Debug)]
struct TestBackend {
    caps: BackendCaps,
    script: Script,
    responses: Mutex<Vec<Vec<TokenEvent>>>,
    generate_calls: AtomicUsize,
}

impl TestBackend {
    fn new(script: Script, responses: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            script,
            responses: Mutex::new(responses),
            generate_calls: AtomicUsize::new(0),
        }
    }

    fn generate_calls(&self) -> usize {
        self.generate_calls.load(Ordering::SeqCst)
    }
}

impl InferenceBackend for TestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        self.generate_calls.fetch_add(1, Ordering::SeqCst);
        let handle: Box<dyn GenerationHandle> = match self.script {
            Script::Endless => Box::new(EndlessHandle {
                aborted: Arc::new(AtomicBool::new(false)),
            }),
            Script::Scripted => {
                let mut guard = self
                    .responses
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let events = if guard.is_empty() {
                    vec![
                        TokenEvent::Content(FINAL_TEXT.to_owned()),
                        TokenEvent::Finish,
                    ]
                } else {
                    guard.remove(0)
                };
                drop(guard);
                Box::new(ScriptedHandle {
                    events: events.into_iter(),
                    aborted: Arc::new(AtomicBool::new(false)),
                })
            }
        };
        Box::pin(async move { Ok(handle) })
    }
}

fn tool_call_response(name: &str, args_json: &str) -> Vec<TokenEvent> {
    vec![
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"{name}\", \"arguments\": {args_json}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]
}

async fn open_app(
    sandbox: &std::path::Path,
    backend: Arc<TestBackend>,
) -> Result<ChatApp, Box<dyn Error>> {
    let mut cfg = ChatConfig::new(sandbox);
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = sandbox.to_string_lossy().to_string();
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok(app)
}

fn answer_yes() -> InputLineFuture {
    Box::pin(async { Some("y\n".to_owned()) })
}

fn answer_eof() -> InputLineFuture {
    Box::pin(async { None })
}

fn synthetic_approval_event() -> ChatEvent {
    ChatEvent::ApprovalRequest {
        id: ApprovalId::new("appr_synthetic_1"),
        tool: ToolName::new("edit_file"),
        args: serde_json::json!({ "path": TEST_FILE_NAME, "old_str": "a", "new_str": "b" }),
        permission: Permission::WriteLocal,
        config_preview: None,
    }
}

#[test]
fn approval_request_renders_terminal_prompt() {
    let event = synthetic_approval_event();
    for style in [RenderStyle::Chat, RenderStyle::Agent] {
        let text = render_event_text(&event, style).expect("render_event_text must succeed");
        assert!(
            text.contains(APPROVAL_HEADER),
            "{style:?}: approval header missing in {text:?}"
        );
        assert!(
            text.contains(APPROVAL_PROMPT_SUFFIX),
            "{style:?}: approval prompt missing in {text:?}"
        );
        assert!(
            text.contains("edit_file"),
            "{style:?}: tool name missing in {text:?}"
        );
        assert!(
            text.contains(TEST_FILE_NAME),
            "{style:?}: arguments missing in {text:?}"
        );
    }
}

#[test]
fn tool_call_and_result_render_one_liners() {
    let call = ChatEvent::ToolCall {
        id: ToolCallId::new("call_1"),
        name: ToolName::new("read_file"),
        args_delta: format!("{{\"path\": \"{TEST_FILE_NAME}\"}}"),
    };
    let result = ChatEvent::ToolResult {
        id: ToolCallId::new("call_1"),
        ok: true,
        preview: TEST_FILE_CONTENT.to_owned(),
        duration: Duration::from_millis(12),
    };
    for style in [RenderStyle::Chat, RenderStyle::Agent] {
        let call_text = render_event_text(&call, style).expect("render_event_text must succeed");
        assert!(
            call_text.contains("read_file"),
            "{style:?}: tool call line missing name: {call_text:?}"
        );
        let result_text =
            render_event_text(&result, style).expect("render_event_text must succeed");
        assert!(
            result_text.contains("Tool succeeded"),
            "{style:?}: tool result line missing status: {result_text:?}"
        );
    }
}

#[tokio::test]
async fn driver_routes_approval_answer_to_app() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join(TEST_FILE_NAME), TEST_FILE_CONTENT)?;
    let backend = Arc::new(TestBackend::new(
        Script::Scripted,
        vec![tool_call_response(
            "edit_file",
            &format!(
                "{{\"path\": \"{TEST_FILE_NAME}\", \"old_str\": \"probe\", \"new_str\": \"changed\"}}"
            ),
        )],
    ));
    let app = Box::pin(open_app(dir.path(), Arc::clone(&backend))).await?;
    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id, UserInput::text("Edit the probe file."))
        .await?;

    let driver = TurnDriver {
        app: &app,
        style: RenderStyle::Chat,
        read_input_line: answer_yes,
        noise_mode: ToolNoiseMode::Compact,
    };
    let outcome = tokio::time::timeout(
        DRIVE_DEADLINE,
        driver.drive(&mut stream, std::future::pending::<()>),
    )
    .await?;

    assert_eq!(outcome, TurnDriveOutcome::Completed);
    assert_eq!(
        std::fs::read_to_string(dir.path().join(TEST_FILE_NAME))?,
        EDITED_FILE_CONTENT,
        "approved edit_file must have modified the sandbox file"
    );
    assert_eq!(
        backend.generate_calls(),
        2,
        "tool step plus one follow-up generation after the approved tool"
    );
    Ok(())
}

#[tokio::test]
async fn first_interrupt_stops_turn() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let backend = Arc::new(TestBackend::new(Script::Endless, Vec::new()));
    let app = Box::pin(open_app(dir.path(), Arc::clone(&backend))).await?;
    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app.send(conv_id, UserInput::text("Talk forever.")).await?;

    let driver = TurnDriver {
        app: &app,
        style: RenderStyle::Agent,
        read_input_line: answer_eof,
        noise_mode: ToolNoiseMode::Compact,
    };
    let fired = AtomicUsize::new(0);
    let started = Instant::now();
    let outcome = tokio::time::timeout(
        DRIVE_DEADLINE,
        driver.drive(&mut stream, || {
            let first = fired.fetch_add(1, Ordering::SeqCst) == 0;
            async move {
                if first {
                    tokio::time::sleep(INTERRUPT_DELAY).await;
                } else {
                    std::future::pending::<()>().await;
                }
            }
        }),
    )
    .await
    .map_err(|err| format!("endless turn did not end after one interrupt: {err}"))?;

    assert_eq!(outcome, TurnDriveOutcome::Stopped);
    assert!(
        started.elapsed() < DRIVE_DEADLINE,
        "turn must end shortly after the interrupt"
    );
    assert_eq!(backend.generate_calls(), 1);
    Ok(())
}

#[tokio::test]
async fn second_interrupt_requests_exit() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let backend = Arc::new(TestBackend::new(Script::Endless, Vec::new()));
    let app = Box::pin(open_app(dir.path(), Arc::clone(&backend))).await?;
    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app.send(conv_id, UserInput::text("Talk forever.")).await?;

    let driver = TurnDriver {
        app: &app,
        style: RenderStyle::Chat,
        read_input_line: answer_eof,
        noise_mode: ToolNoiseMode::Compact,
    };
    let fired = AtomicUsize::new(0);
    let outcome = tokio::time::timeout(
        DRIVE_DEADLINE,
        driver.drive(&mut stream, || {
            let first = fired.fetch_add(1, Ordering::SeqCst) == 0;
            async move {
                if first {
                    tokio::time::sleep(INTERRUPT_DELAY).await;
                }
            }
        }),
    )
    .await
    .map_err(|err| format!("driver did not return after two interrupts: {err}"))?;

    assert_eq!(outcome, TurnDriveOutcome::ExitRequested);
    Ok(())
}

#[test]
fn test_turn_tool_tracker_categorization_and_artifacts() {
    let mut tracker = TurnToolTracker::new();
    assert_eq!(tracker.noise_mode, ToolNoiseMode::Compact);

    let script_id = ToolCallId::new("call_cmd_1");
    tracker.record_tool_call(
        script_id.clone(),
        ToolName::new("run_command"),
        r#"{"CommandLine": "cargo test -p flm-cli"}"#.to_owned(),
    );
    tracker.record_tool_result(
        &script_id,
        true,
        "test result: ok".to_owned(),
        Duration::from_millis(420),
    );

    let read_id = ToolCallId::new("call_read_1");
    tracker.record_tool_call(
        read_id.clone(),
        ToolName::new("view_file"),
        r#"{"AbsolutePath": "/workspace/crates/flm-cli/Cargo.toml"}"#.to_owned(),
    );
    tracker.record_tool_result(
        &read_id,
        true,
        "[package]\nname = \"flm-cli\"".to_owned(),
        Duration::from_millis(15),
    );

    let write_id = ToolCallId::new("call_write_1");
    tracker.record_tool_call(
        write_id.clone(),
        ToolName::new("write_to_file"),
        r#"{"TargetFile": "/workspace/crates/flm-cli/src/cmd/mod.rs"}"#.to_owned(),
    );
    tracker.record_tool_result(
        &write_id,
        true,
        "File written successfully".to_owned(),
        Duration::from_millis(50),
    );

    assert_eq!(tracker.steps.len(), 3);
    assert_eq!(tracker.executed_scripts.len(), 1);
    assert_eq!(tracker.executed_scripts[0].command, "cargo test -p flm-cli");
    assert!(tracker.executed_scripts[0].ok);

    assert_eq!(tracker.explored_files.len(), 1);
    assert_eq!(
        tracker.explored_files[0],
        "/workspace/crates/flm-cli/Cargo.toml"
    );

    assert_eq!(tracker.edited_files.len(), 1);
    assert_eq!(
        tracker.edited_files[0],
        "/workspace/crates/flm-cli/src/cmd/mod.rs"
    );

    let status = tracker.format_status_line(Some("run_command"));
    assert!(status.contains("Explored 1 files"));
    assert!(status.contains("Edited 1 files"));
    assert!(status.contains("Ran 1 scripts"));
    assert!(status.contains("running: run_command"));

    let artifacts = tracker.format_run_artifacts_summary();
    assert!(artifacts.contains("Run Artifacts"));
    assert!(artifacts.contains("Explored files (1):"));
    assert!(artifacts.contains("Executed scripts (1):"));
    assert!(artifacts.contains("Edited files (1):"));

    let scripts_table = tracker.format_scripts_table();
    assert!(scripts_table.contains("Executed Scripts (1 total)"));
    assert!(scripts_table.contains("cargo test -p flm-cli"));

    let files_list = tracker.format_files_list();
    assert!(files_list.contains("Explored Files (1 total)"));
    assert!(files_list.contains("Edited Files (1 total)"));

    let fold_res = tracker.fold_step("call_cmd_1");
    assert!(fold_res.contains("Folded 1 tool step(s)"));

    let unfold_res = tracker.unfold_step("call_cmd_1");
    assert!(unfold_res.contains("run_command"));
    assert!(unfold_res.contains("cargo test -p flm-cli"));
}
