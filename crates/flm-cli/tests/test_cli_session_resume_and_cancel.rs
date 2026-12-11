// verification-level: V5
//! End-to-end regression tests for `CLI-1` through `CLI-4`:
//! - `CLI-1`: `resolve_or_resume_cli_conversation` (`--resume <id>`, `--continue`, `--fork`) and
//!   `persist_active_cli_session` updating `SessionState.active_conversation_id`.
//! - `CLI-2`: `is_cli_exit_command` (`exit`, `quit`, `/exit`, `/quit`) and `InteractiveCliPromptSession`
//!   honoring `InteractionEffect::ExitApplication` (`Ctrl+D` / `Ctrl+Q`).
//! - `CLI-3`: `TurnDriver::drive` active tool-call cancellation on first Ctrl+C, 2-second
//!   `DOUBLE_CTRL_C_WINDOW_SECS` exit window, and `flm run` interrupt flag transitions.
//! - `CLI-4`: Headless `flm agent --prompt` trajectory persistence (`persist_headless_agent_trajectory`)
//!   and multi-turn resume (`load_resumed_headless_messages`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    error::Error,
    str::FromStr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, GenerationHandle, InferenceBackend, Message,
    NextEventFuture, Role, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, ModelStatus, PresetId, UserInput,
    interaction::SimulatedClock,
};
use flm_cli::{
    cmd::{
        CliSessionResumeOptions, clear_run_interrupt, is_cli_exit_command, is_run_interrupted,
        load_resumed_headless_messages, persist_active_cli_session,
        persist_headless_agent_trajectory, request_run_interrupt,
        resolve_or_resume_cli_conversation,
        turn_driver::{
            DOUBLE_CTRL_C_WINDOW_SECS, InputLineFuture, RenderStyle, ToolNoiseMode,
            TurnDriveOutcome, TurnDriver,
        },
    },
    repl_editor::{
        ExternalEditorRunner, InteractiveCliPromptSession, ScriptedMemoryTerminalIo,
        TerminalInputEvent,
    },
};
use flm_config::{KeybindingConfig, Keystroke};

fn key(raw: &str) -> Result<TerminalInputEvent, <Keystroke as FromStr>::Err> {
    Ok(TerminalInputEvent::Key(Keystroke::from_str(raw)?))
}

fn answer_eof() -> InputLineFuture {
    Box::pin(async { None })
}

#[derive(Debug)]
struct ScriptedHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
    delay_per_event: Duration,
}

impl GenerationHandle for ScriptedHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let delay = self.delay_per_event;
        Box::pin(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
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

#[derive(Debug)]
struct TestChatBackend {
    caps: BackendCaps,
    responses: Mutex<Vec<Vec<TokenEvent>>>,
    delay_per_event: Duration,
}

impl TestChatBackend {
    fn new(responses: Vec<Vec<TokenEvent>>, delay_per_event: Duration) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            responses: Mutex::new(responses),
            delay_per_event,
        }
    }
}

impl InferenceBackend for TestChatBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let mut guard = self
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let events = if guard.is_empty() {
            vec![
                TokenEvent::Content("Completed reply.".to_owned()),
                TokenEvent::Finish,
            ]
        } else {
            guard.remove(0)
        };
        drop(guard);
        let handle: Box<dyn GenerationHandle> = Box::new(ScriptedHandle {
            events: events.into_iter(),
            aborted: Arc::new(AtomicBool::new(false)),
            delay_per_event: self.delay_per_event,
        });
        Box::pin(async move { Ok(handle) })
    }
}

async fn open_test_app(
    sandbox: &std::path::Path,
    backend: Arc<TestChatBackend>,
) -> Result<ChatApp, Box<dyn Error>> {
    let mut cfg = ChatConfig::new(sandbox);
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = sandbox.to_string_lossy().to_string();
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok(app)
}

/// `CLI-1`: Verify `resolve_or_resume_cli_conversation` with default creation, `--continue`,
/// `--resume <id>`, and `--fork`, and verify `persist_active_cli_session` writes `SessionState`.
#[tokio::test]
async fn test_cli_1_resolve_resume_continue_and_fork_conversation() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let store_dir = dir.path().join("chat_store");
    std::fs::create_dir_all(&store_dir)?;

    let backend = Arc::new(TestChatBackend::new(Vec::new(), Duration::ZERO));
    let app = Box::pin(open_test_app(&store_dir, backend)).await?;

    // 1. Create initial conversation and run a turn so it has persisted history
    let (initial_conv, _resumed) = resolve_or_resume_cli_conversation(
        &app,
        &CliSessionResumeOptions::default(),
        PresetId::assistant(),
    )
    .await?;

    let mut stream = app
        .send(
            initial_conv.clone(),
            UserInput::text("Hello from turn one."),
        )
        .await?;
    while stream.next().await.is_some() {}
    persist_active_cli_session(&app, &initial_conv).await;

    let saved = app
        .get_session_state()
        .await?
        .ok_or("Expected SessionState to be persisted")?;
    assert_eq!(
        saved.active_conversation_id.as_ref(),
        Some(&initial_conv),
        "SessionState must persist active_conversation_id"
    );

    // 2. --continue resolves the persisted active_conversation_id
    let (continued_conv, _) = resolve_or_resume_cli_conversation(
        &app,
        &CliSessionResumeOptions {
            resume: false,
            resume_id: None,
            continue_session: true,
            fork: false,
        },
        PresetId::assistant(),
    )
    .await?;
    assert_eq!(
        continued_conv, initial_conv,
        "--continue must resume the active conversation from SessionState"
    );

    // 3. --resume <prefix> resolves the exact conversation
    let prefix = initial_conv
        .as_str()
        .get(..8.min(initial_conv.as_str().len()))
        .unwrap_or(initial_conv.as_str());
    let (resumed_by_prefix, _) = resolve_or_resume_cli_conversation(
        &app,
        &CliSessionResumeOptions {
            resume: true,
            resume_id: Some(prefix),
            continue_session: false,
            fork: false,
        },
        PresetId::assistant(),
    )
    .await?;
    assert_eq!(resumed_by_prefix, initial_conv);

    // 4. --resume <nonexistent> fails loudly
    let missing_res = resolve_or_resume_cli_conversation(
        &app,
        &CliSessionResumeOptions {
            resume: true,
            resume_id: Some("conv_does_not_exist_999"),
            continue_session: false,
            fork: false,
        },
        PresetId::assistant(),
    )
    .await;
    assert!(
        missing_res.is_err(),
        "--resume with unknown conversation ID must fail loudly"
    );

    // 5. --continue --fork clones the conversation into a new ID with preserved messages
    let (forked_conv, _) = resolve_or_resume_cli_conversation(
        &app,
        &CliSessionResumeOptions {
            resume: false,
            resume_id: None,
            continue_session: true,
            fork: true,
        },
        PresetId::assistant(),
    )
    .await?;
    assert_ne!(
        forked_conv, initial_conv,
        "--fork must create a distinct conversation ID"
    );
    let forked_tree = app.get_conversation(&forked_conv).await?;
    assert!(
        !forked_tree.active_messages().is_empty(),
        "Forked conversation must copy message history from source conversation"
    );

    Ok(())
}

/// `CLI-4`: Verify headless `flm agent --prompt` trajectory persistence and multi-turn resumption.
#[tokio::test]
async fn test_cli_4_headless_agent_trajectory_persistence_and_resume() -> Result<(), Box<dyn Error>>
{
    let dir = tempfile::tempdir()?;
    let store_dir = dir.path().join("headless_store");
    let workdir = dir.path().join("workspace");
    std::fs::create_dir_all(&store_dir)?;
    std::fs::create_dir_all(&workdir)?;

    let messages = vec![
        Message::user("Inspect workspace status"),
        Message::new(Role::Assistant, "Workspace is clean."),
    ];

    let conv_id = persist_headless_agent_trajectory(&store_dir, &workdir, None, &messages).await?;

    // Resume via --continue
    let (resumed_id_continue, loaded_continue) = load_resumed_headless_messages(
        &store_dir,
        &workdir,
        &CliSessionResumeOptions {
            resume: false,
            resume_id: None,
            continue_session: true,
            fork: false,
        },
    )
    .await
    .ok_or("Expected load_resumed_headless_messages(--continue) to return Some")?;
    assert_eq!(resumed_id_continue, conv_id);
    assert_eq!(loaded_continue.len(), 2);
    let first_msg = loaded_continue.first().ok_or("missing first message")?;
    let second_msg = loaded_continue.get(1).ok_or("missing second message")?;
    assert_eq!(first_msg.role, Role::User);
    assert_eq!(
        first_msg.content,
        vec![flm_agent::ContentPart::Text(
            "Inspect workspace status".to_owned()
        )]
    );
    assert_eq!(second_msg.role, Role::Assistant);
    assert_eq!(
        second_msg.content,
        vec![flm_agent::ContentPart::Text(
            "Workspace is clean.".to_owned()
        )]
    );

    // Resume via --resume <id> + --fork
    let (resumed_id_fork, loaded_fork) = load_resumed_headless_messages(
        &store_dir,
        &workdir,
        &CliSessionResumeOptions {
            resume: true,
            resume_id: Some(conv_id.as_str()),
            continue_session: false,
            fork: true,
        },
    )
    .await
    .ok_or("Expected load_resumed_headless_messages(--resume --fork) to return Some")?;
    assert_ne!(
        resumed_id_fork, conv_id,
        "Forking a headless trajectory must allocate a new conversation ID"
    );
    assert_eq!(loaded_fork.len(), 2);

    Ok(())
}

/// `CLI-2`: Verify `is_cli_exit_command` and `InteractiveCliPromptSession::is_exit_requested` on
/// `Ctrl+D` and `Ctrl+Q`.
#[test]
fn test_cli_2_exit_commands_and_raw_terminal_ctrl_d_ctrl_q() {
    for cmd in ["exit", "quit", "/exit", "/quit", "  EXIT  ", "\t/Quit\n"] {
        assert!(
            is_cli_exit_command(cmd),
            "Expected {cmd:?} to be recognized as a CLI exit command"
        );
    }
    for non_exit in ["", "exit strategy", "quit_now", "/exit_plan", "hello"] {
        assert!(
            !is_cli_exit_command(non_exit),
            "Expected {non_exit:?} not to trigger CLI exit"
        );
    }

    // Verify Ctrl+D on empty buffer sets is_exit_requested() and terminates read_prompt immediately
    let clock_d = Arc::new(SimulatedClock::new(0));
    let events_d = vec![
        key("ctrl+d").expect("valid keystroke"),
        // Trailing keystrokes must never be consumed once ExitApplication fires
        key("a").expect("valid keystroke"),
        key("enter").expect("valid keystroke"),
    ];
    let mut term_d = ScriptedMemoryTerminalIo::new(events_d, clock_d.clone());
    let mut session_d = InteractiveCliPromptSession::new(
        KeybindingConfig::default(),
        clock_d,
        ExternalEditorRunner::new(),
    );
    let out_d = session_d
        .read_prompt(&mut term_d)
        .expect("Ctrl+D read_prompt must succeed");
    assert_eq!(out_d, None, "Ctrl+D on empty buffer must return Ok(None)");
    assert!(
        session_d.is_exit_requested(),
        "Ctrl+D on empty buffer must mark session.is_exit_requested() = true"
    );

    // Verify Ctrl+Q also sets is_exit_requested() and terminates read_prompt immediately
    let clock_q = Arc::new(SimulatedClock::new(0));
    let events_q = vec![
        key("ctrl+q").expect("valid keystroke"),
        key("b").expect("valid keystroke"),
        key("enter").expect("valid keystroke"),
    ];
    let mut term_q = ScriptedMemoryTerminalIo::new(events_q, clock_q.clone());
    let mut session_q = InteractiveCliPromptSession::new(
        KeybindingConfig::default(),
        clock_q,
        ExternalEditorRunner::new(),
    );
    let out_q = session_q
        .read_prompt(&mut term_q)
        .expect("Ctrl+Q read_prompt must succeed");
    assert_eq!(out_q, None, "Ctrl+Q must return Ok(None)");
    assert!(
        session_q.is_exit_requested(),
        "Ctrl+Q must mark session.is_exit_requested() = true"
    );
}

/// `CLI-3`: Verify `TurnDriver` double-Ctrl+C window (`DOUBLE_CTRL_C_WINDOW_SECS`) and `flm run`
/// interrupt state transitions.
#[tokio::test]
async fn test_cli_3_turn_driver_double_ctrl_c_window_and_run_interrupt()
-> Result<(), Box<dyn Error>> {
    assert_eq!(DOUBLE_CTRL_C_WINDOW_SECS, 2);

    // 1. Verify flm run interrupt flag transitions
    clear_run_interrupt();
    assert!(!is_run_interrupted());
    request_run_interrupt();
    assert!(is_run_interrupted());
    clear_run_interrupt();
    assert!(!is_run_interrupted());

    // 2. Verify TurnDriver with a single Ctrl+C stops the turn cleanly (TurnDriveOutcome::Stopped)
    let dir = tempfile::tempdir()?;
    let many_tokens_single: Vec<TokenEvent> = (0..60)
        .map(|idx| TokenEvent::Content(format!("tok{idx} ")))
        .collect();
    let many_tokens_double: Vec<TokenEvent> = (0..60)
        .map(|idx| TokenEvent::Content(format!("tok{idx} ")))
        .collect();
    let backend = Arc::new(TestChatBackend::new(
        vec![many_tokens_single, many_tokens_double],
        Duration::from_millis(20),
    ));
    let app = Box::pin(open_test_app(dir.path(), backend)).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut single_stream = app
        .send(conv_id.clone(), UserInput::text("Single Ctrl+C turn."))
        .await?;
    let driver = TurnDriver {
        app: &app,
        style: RenderStyle::Agent,
        read_input_line: answer_eof,
        noise_mode: ToolNoiseMode::Compact,
    };
    let single_interrupts = AtomicUsize::new(0);
    let single_outcome = driver
        .drive(&mut single_stream, || {
            let seq = single_interrupts.fetch_add(1, Ordering::SeqCst);
            async move {
                if seq == 0 {
                    tokio::time::sleep(Duration::from_millis(30)).await;
                } else {
                    std::future::pending::<()>().await;
                }
            }
        })
        .await;
    assert_eq!(
        single_outcome,
        TurnDriveOutcome::Stopped,
        "First Ctrl+C must stop the active turn and return TurnDriveOutcome::Stopped"
    );

    // 3. Verify TurnDriver with two rapid interrupts (< 2s) returns ExitRequested
    let mut double_stream = app
        .send(conv_id, UserInput::text("Double Ctrl+C turn."))
        .await?;
    let interrupts = AtomicUsize::new(0);
    let outcome = driver
        .drive(&mut double_stream, || {
            let seq = interrupts.fetch_add(1, Ordering::SeqCst);
            async move {
                if seq == 0 {
                    tokio::time::sleep(Duration::from_millis(30)).await;
                } else if seq == 1 {
                    // Immediate second Ctrl+C within DOUBLE_CTRL_C_WINDOW_SECS
                } else {
                    std::future::pending::<()>().await;
                }
            }
        })
        .await;
    assert_eq!(
        outcome,
        TurnDriveOutcome::ExitRequested,
        "Second Ctrl+C within DOUBLE_CTRL_C_WINDOW_SECS must return TurnDriveOutcome::ExitRequested"
    );

    Ok(())
}
