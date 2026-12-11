// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L126.B.1`:
//! 1. `spawn_reactive_inbox_wakeup_watcher` single-dispatch invariant (no double-send bug) & extended background horizon
//! 2. `ShellTool` (`Stdio::piped()`) + `ManageTasksTool` (`send_input`) delivering live stdin to background child processes (`read line; echo "got:$line"` & `cat`)
//! 3. `flm-box` `applet_timeout` (`ExitCode: 124`), `OsBoxVfs::http_get` live TCP fallback, and `flm-chat` `/schedule`, `/init`, and `/verify` recipe parsing.
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, Tool as _,
    config::AgentConfig,
    durable::{AsyncTaskId, ToolIdempotencyClass},
    inbox::{
        AgentInbox, AgentInboxMessage, AsyncToolLaunchSpec, AsyncToolRuntime, ToolCallOutcome,
    },
    tools::{ManageTasksTool, ShellTool, TimerWheelService},
};
use flm_box::{BoxEnv, BoxVfs, InMemoryBoxVfs, OsBoxVfs, execute_pipeline};
use flm_chat::{ChatApp, ChatConfig, UserInput, VerifyRecipe, types::PresetId};
use tempfile::tempdir;

#[derive(Debug)]
struct SingleStreamHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for SingleStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct CountingWakeupBackend {
    caps: BackendCaps,
    turn_count: AtomicUsize,
}

impl CountingWakeupBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            turn_count: AtomicUsize::new(0),
        }
    }
}

impl InferenceBackend for CountingWakeupBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let turn_idx = self.turn_count.fetch_add(1, Ordering::SeqCst) + 1;
        let reply = format!("Completed turn #{turn_idx}");
        let events = vec![TokenEvent::Content(reply), TokenEvent::Finish];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(SingleStreamHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_reactive_inbox_wakeup_dispatches_idle_wakeup_exactly_once() {
    let dir = tempdir().expect("tempdir");
    let backend = Arc::new(CountingWakeupBackend::new());
    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend.clone())
        .await
        .expect("open ChatApp");

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");
    app.catalogue().write().await.set_status(
        flm_chat::DEFAULT_MODEL_NAME,
        flm_chat::ModelStatus::Ready,
        None,
    );

    // Execute Turn 1
    let mut stream1 = app
        .send(conv_id.clone(), UserInput::text("Launch background job"))
        .await
        .expect("send turn 1");
    while stream1.next().await.is_some() {}
    assert_eq!(backend.turn_count.load(Ordering::SeqCst), 1);

    // Deliver AsyncToolCompleted while conv_id is idle
    tokio::time::sleep(Duration::from_millis(120)).await;
    let msg_id = app.inbox().deliver(
        conv_id.as_str(),
        AgentInboxMessage::AsyncToolCompleted {
            task_id: AsyncTaskId::from_seq(1),
            tool_name: "shell".to_owned(),
            duration_ms: 120,
            is_error: false,
            output_text: "background_job_result_ok".to_owned(),
        },
        1_000,
    );
    assert_ne!(msg_id, "");

    // Wait for reactive wakeup turn to complete and verify it does NOT fire a duplicate 3rd turn
    tokio::time::sleep(Duration::from_millis(450)).await;
    assert_eq!(
        backend.turn_count.load(Ordering::SeqCst),
        2,
        "reactive inbox wakeup must execute Turn 2 exactly once (not twice)"
    );
    let queue_after = app.get_queue(&conv_id).await;
    assert_eq!(
        queue_after.len(),
        0,
        "turn queue must remain empty after idle wakeup send"
    );
}

#[tokio::test]
async fn test_shell_tool_and_manage_tasks_send_input_delivers_stdin_to_background_child() {
    let ws_dir = tempdir().expect("tempdir");
    let inbox = AgentInbox::default();
    let runtime = AsyncToolRuntime::new(inbox.clone()).with_upgrade_threshold_ms(50);
    let wheel = TimerWheelService::new(inbox.clone());
    let manage_tool = ManageTasksTool::new(runtime.clone(), wheel);

    let mut agent_cfg = AgentConfig::default();
    agent_cfg.shell.full_shell = true;
    agent_cfg.sandbox.app_local_root = ws_dir.path().to_string_lossy().into_owned();
    let shell_tool = ShellTool::new(agent_cfg)
        .with_workspace_root(ws_dir.path().to_path_buf())
        .with_default_cwd(ws_dir.path().to_path_buf());

    let args = serde_json::json!({
        "command": "read line; echo \"got:$line\""
    });
    let shell_clone = shell_tool.clone();
    let args_clone = args.clone();

    let outcome = runtime
        .execute_or_promote(
            AsyncToolLaunchSpec {
                owner_run_id: "run_stdin_test".to_owned(),
                tool_name: "shell".to_owned(),
                args_json: args.to_string(),
                idempotency: ToolIdempotencyClass::IdempotentRetryable,
                run_async: true,
                started_at_ms: 100,
            },
            async move { shell_clone.execute(&args_clone).await },
        )
        .await;

    let ToolCallOutcome::PendingAsync { task_id, .. } = outcome else {
        panic!("expected PendingAsync for backgrounded shell command");
    };

    // Give the child shell process a moment to spawn and block on `read line`
    tokio::time::sleep(Duration::from_millis(80)).await;

    let send_res = manage_tool
        .execute(&serde_json::json!({
            "action": "send_input",
            "id": task_id.as_str(),
            "input": "hello_l126_stdin"
        }))
        .await
        .expect("manage_tasks send_input must succeed");
    assert_eq!(send_res["sent"].as_bool(), Some(true));

    // Wait for the child process to echo `got:hello_l126_stdin` and exit
    let mut completed_output = None;
    for _ in 0..40 {
        let tasks = runtime.list_tasks();
        if let Some(rec) = tasks.iter().find(|t| t.task_id == task_id)
            && let flm_agent::durable::DurableAsyncTaskState::Completed {
                ref output_text,
                is_error,
                ..
            } = rec.state
        {
            assert!(
                !is_error,
                "shell task must complete without error: {output_text}"
            );
            completed_output = Some(output_text.clone());
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let out_str =
        completed_output.expect("background shell task must finish after receiving stdin");
    assert!(
        out_str.contains("got:hello_l126_stdin"),
        "expected stdout to contain 'got:hello_l126_stdin', got: {out_str}"
    );
}

#[tokio::test]
async fn test_applet_timeout_osbox_http_get_and_slash_commands_schedule_init_verify() {
    // 1. Verify applet_timeout enforces wall-clock deadline and returns exit_code 124
    let vfs = InMemoryBoxVfs::new("/workspace");
    let mut env = BoxEnv::new("/workspace");
    let timeout_out =
        execute_pipeline("timeout 0.02s sleep 1", &vfs, &mut env).expect("execute timeout command");
    assert_eq!(
        timeout_out.exit_code, 124,
        "applet_timeout must return exit code 124 when command exceeds duration"
    );

    let fast_out = execute_pipeline("timeout 2s echo fast_ok", &vfs, &mut env)
        .expect("execute fast command under timeout");
    assert_eq!(fast_out.exit_code, 0);
    assert!(fast_out.stdout.contains("fast_ok"));

    // 2. Verify OsBoxVfs::http_get blocks raw loopback SSRF and serves registered routes
    let host_dir = tempdir().expect("tempdir");
    let os_vfs = OsBoxVfs::new(&host_dir.path().to_string_lossy());
    let ssrf_err = os_vfs
        .http_get("http://127.0.0.1:9/test")
        .expect_err("OsBoxVfs::http_get must block raw loopback SSRF");
    assert!(
        ssrf_err.to_string().contains("SSRF blocked"),
        "unexpected loopback error: {ssrf_err}"
    );
    os_vfs
        .register_http_route("https://mock.local/test", b"live_tcp_body_ok".to_vec())
        .expect("register mock route");
    let body = os_vfs
        .http_get("https://mock.local/test")
        .expect("OsBoxVfs::http_get registered route");
    assert_eq!(String::from_utf8_lossy(&body), "live_tcp_body_ok");

    // 3. Verify VerifyRecipe::parse_cli_args produces real cargo commands instead of echo build_ok
    let recipe = VerifyRecipe::parse_cli_args("edge-worker --save-skill");
    assert!(recipe.save_skill);
    assert!(
        recipe.build_command.contains("cargo check")
            || recipe.build_command.contains("cargo test --no-run"),
        "unexpected build_command: {}",
        recipe.build_command
    );
    assert!(!recipe.build_command.contains("echo build_ok"));

    // 4. Verify /init writes AGENTS.md in workspace and /schedule parses intervals (`every 5m`, `30s`)
    let store_dir = tempdir().expect("store tempdir");
    let ws_root = tempdir().expect("workspace tempdir");
    let backend = Arc::new(CountingWakeupBackend::new());
    let mut cfg = ChatConfig::new(store_dir.path());
    cfg.auto_title = false;
    cfg.workdir = ws_root.path().to_path_buf();
    let app = ChatApp::open(cfg, backend).await.expect("open ChatApp");
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");

    let init_outcome = app
        .execute_slash_command(&conv_id, "/init")
        .await
        .expect("execute /init");
    assert!(matches!(
        init_outcome,
        flm_chat::SlashCommandOutcome::Message(ref msg) if msg.contains("Initialized workspace")
    ));
    assert!(
        ws_root.path().join("AGENTS.md").exists(),
        "/init must create AGENTS.md in workspace root"
    );

    let sched_5m = app
        .execute_slash_command(&conv_id, "/schedule every 5m")
        .await
        .expect("execute /schedule every 5m");
    assert!(matches!(
        sched_5m,
        flm_chat::SlashCommandOutcome::Message(ref msg) if msg.contains("interval_ms=300000")
    ));

    let sched_30s = app
        .execute_slash_command(&conv_id, "/schedule 30s")
        .await
        .expect("execute /schedule 30s");
    assert!(matches!(
        sched_30s,
        flm_chat::SlashCommandOutcome::Message(ref msg) if msg.contains("interval_ms=30000")
    ));
}
