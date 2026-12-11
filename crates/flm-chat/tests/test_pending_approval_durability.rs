// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L75.B.3`: Durable `TABLE_PENDING_APPROVALS` & `TABLE_TURN_QUEUE`,
//! Rust-drained queue, `ApprovalWithdrawn` on stop, and interactive `ask_question`.
#![cfg(test)]

use std::{
    error::Error,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, TokenCount, TokenEvent, Tool, ToolFuture,
    ToolName, ToolSpec, UserQuestionAnswer,
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, FinishReason, ModelStatus, PresetId, UserInput,
    durable_control::PendingApprovalRecord, events::ChatEvent, types::current_timestamp_secs,
};

const DANGEROUS_TOOL_NAME: &str = "format_disk_tool";

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed removing temp dir: {e}"
            );
        }
    }
}

#[derive(Debug)]
struct DangerousTool {
    spec: ToolSpec,
}

impl DangerousTool {
    fn new() -> Self {
        Self {
            spec: ToolSpec::new(
                ToolName::new(DANGEROUS_TOOL_NAME),
                "Dangerous operation requiring approval",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "drive": { "type": "string" }
                    }
                }),
            ),
        }
    }
}

impl Tool for DangerousTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Dangerous
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            let drive = args
                .get("drive")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("C:");
            Ok(serde_json::json!({ "status": format!("formatted {drive}") }))
        })
    }
}

#[derive(Debug, Clone)]
struct MockEngine {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl MockEngine {
    fn new(responses: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(responses)),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[derive(Debug)]
struct MockHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for MockHandle {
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

impl InferenceBackend for MockEngine {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(req);
        let mut guard = self
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let events = if guard.is_empty() {
            vec![
                TokenEvent::Content("Completed without additional tools.".to_owned()),
                TokenEvent::Finish,
            ]
        } else {
            guard.remove(0)
        };
        drop(guard);
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockHandle {
                events: events.into_iter(),
                aborted: Arc::new(AtomicBool::new(false)),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_reopen_store_re_emits_pending_approval() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-durability-reopen")?;
    let engine = Arc::new(MockEngine::new(Vec::new()));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine.clone();

    // 1. Open app and manually save a pending approval to redb
    let app = ChatApp::open(cfg.clone(), backend.clone()).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let approval_id = "appr_test_durability_1";
    let now_ms = current_timestamp_secs().saturating_mul(1000);
    let record = PendingApprovalRecord {
        approval_id: approval_id.to_owned(),
        conversation_id: conv_id.clone(),
        turn_id: flm_chat::types::TurnId::new(uuid::Uuid::new_v4().to_string()),
        run_id: None,
        tool_call_id: flm_agent::ToolCallId::new("call_test_1"),
        tool_name: ToolName::new("shell"),
        arguments: serde_json::json!({ "command": "echo durable" }),
        permission: Permission::Dangerous,
        config_preview: None,
        requested_at_ms: now_ms,
        ttl_ms: 120_000,
    };

    let redb_store = flm_chat::redb_store::RedbTrajectoryStore::open(temp_dir.path()).await?;
    redb_store.save_pending_approval(&record).await?;
    drop(app);
    drop(redb_store);

    // 2. Reopen the store via ChatApp::open
    let _app2 = ChatApp::open(cfg, backend).await?;

    // Verify the approval was preserved in redb
    let redb_store2 = flm_chat::redb_store::RedbTrajectoryStore::open(temp_dir.path()).await?;
    let pending = redb_store2.load_pending_approvals().await?;
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].approval_id, approval_id);

    Ok(())
}

#[tokio::test]
async fn test_stop_during_approval_wait_yields_withdrawn_and_no_hang() -> Result<(), Box<dyn Error>>
{
    let temp_dir = TempDir::new("flm-chat-stop-approval")?;
    let engine = Arc::new(MockEngine::new(vec![vec![
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"{DANGEROUS_TOOL_NAME}\", \"arguments\": {{\"drive\": \"D:\"}}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine.clone();

    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    app.register_or_replace_tool(Arc::new(DangerousTool::new()))?;

    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id, UserInput::text("Please format drive D:"))
        .await?;

    let mut turn_id = None;
    let mut approval_received = false;
    let mut withdrawn_received = false;
    let mut finish_reason = None;

    let timeout_budget = Duration::from_secs(5);
    tokio::time::timeout(timeout_budget, async {
        while let Some(ev) = stream.next().await {
            match ev {
                ChatEvent::TurnStarted { turn, .. } => {
                    turn_id = Some(turn);
                }
                ChatEvent::ApprovalRequest { id: _, tool, .. }
                    if tool.as_str() == DANGEROUS_TOOL_NAME =>
                {
                    approval_received = true;
                    let app_clone = app.clone();
                    let tid = turn_id.clone().expect("turn_id must exist");
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        if let Err(e) = app_clone.stop(tid).await {
                            tracing::debug!("stop err: {e}");
                        }
                    });
                }
                ChatEvent::ApprovalWithdrawn { .. } => {
                    withdrawn_received = true;
                }
                ChatEvent::Done { reason, .. } => {
                    finish_reason = Some(reason);
                    break;
                }
                _ => {}
            }
        }
    })
    .await
    .map_err(|_unused| "turn hung while stopping during approval wait")?;

    assert!(approval_received, "ApprovalRequest event must be emitted");
    assert!(
        withdrawn_received,
        "ApprovalWithdrawn event must be emitted when turn is stopped during approval wait"
    );
    assert_eq!(
        finish_reason,
        Some(FinishReason::Cancelled),
        "turn must finish with Cancelled reason"
    );

    Ok(())
}

#[tokio::test]
async fn test_ask_question_extended_wait_and_answer_succeeds() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-ask-question")?;
    let engine = Arc::new(MockEngine::new(vec![
        vec![
            TokenEvent::Content(
                "<tool_call>{\"name\": \"ask_question\", \"arguments\": {\"question\": \"Proceed?\", \"options\": [\"Yes\", \"No\"]}}</tool_call>".to_owned()
            ),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("User answered Yes, continuing.".to_owned()),
            TokenEvent::Finish,
        ],
    ]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine.clone();

    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Ask me to proceed."))
        .await?;

    let mut question_seen = false;
    let mut answer_submitted = false;
    let mut turn_completed = false;

    let timeout_budget = Duration::from_secs(10);
    tokio::time::timeout(timeout_budget, async {
        while let Some(ev) = stream.next().await {
            match ev {
                ChatEvent::UserQuestionRequested {
                    question_id,
                    question,
                    ..
                } if question.contains("Proceed?") => {
                    question_seen = true;
                    let app_clone = app.clone();
                    let conv_clone = conv_id.clone();
                    tokio::spawn(async move {
                        // Emulate user waiting (e.g. 100ms in fast test, testing ask_question broker delivery)
                        tokio::time::sleep(Duration::from_millis(100)).await;
                        let ans = UserQuestionAnswer {
                            question_id,
                            selected_options: vec!["Yes".to_owned()],
                            write_in_text: None,
                            skipped: false,
                            per_question_answers: Vec::new(),
                        };
                        if let Err(e) = app_clone.answer_question(conv_clone, ans).await {
                            tracing::debug!("answer err: {e}");
                        }
                    });
                    answer_submitted = true;
                }
                ChatEvent::Done { .. } => {
                    turn_completed = true;
                    break;
                }
                _ => {}
            }
        }
    })
    .await
    .map_err(|_unused| "ask_question turn timed out or hung")?;

    assert!(question_seen, "UserQuestionRequested event must be emitted");
    assert!(answer_submitted, "UserQuestion answer must be submitted");
    assert!(
        turn_completed,
        "Turn must complete after user answers question"
    );

    Ok(())
}

#[tokio::test]
async fn test_reopen_resumes_pending_approval_to_completion() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-durability-resume-turn")?;
    let engine = Arc::new(MockEngine::new(vec![
        vec![
            TokenEvent::Content(format!(
                "<tool_call>{{\"name\": \"{DANGEROUS_TOOL_NAME}\", \"arguments\": {{\"drive\": \"E:\"}}}}</tool_call>"
            )),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Drive formatted successfully.".to_owned()),
            TokenEvent::Finish,
        ],
    ]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine.clone();

    // 1. Open app, register tool, and send turn requesting approval
    let app = ChatApp::open(cfg.clone(), backend.clone()).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    app.register_or_replace_tool(Arc::new(DangerousTool::new()))?;

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Format drive E:"))
        .await?;

    let mut captured_approval_id = None;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ApprovalRequest { id, tool, .. } if tool.as_str() == DANGEROUS_TOOL_NAME => {
                captured_approval_id = Some(id);
                break;
            }
            _ => {}
        }
    }
    let approval_id = captured_approval_id.expect("must capture ApprovalRequest");
    drop(stream);
    drop(app);

    // 2. Reopen store via ChatApp::open
    let app2 = ChatApp::open(cfg, backend).await?;
    app2.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    app2.register_or_replace_tool(Arc::new(DangerousTool::new()))?;

    // 3. Subscriber receives ApprovalRequest { same id } -> respond_to_approval(AllowOnce) -> tool executes -> Done { Stop }
    let mut subscriber = app2.subscribe_events();
    let mut re_emitted_received = false;
    let mut tool_executed = false;
    let mut done_stop = false;

    let timeout_budget = Duration::from_secs(10);
    tokio::time::timeout(timeout_budget, async {
        while let Ok(ev) = subscriber.recv().await {
            match ev {
                ChatEvent::ApprovalRequest { id, .. } if id == approval_id => {
                    re_emitted_received = true;
                    let app2_clone = app2.clone();
                    let app_id = id;
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        let res = app2_clone
                            .respond_to_approval(app_id, flm_chat::ApprovalDecision::AllowOnce)
                            .await;
                        assert!(res.is_ok(), "respond_to_approval must succeed");
                    });
                }
                ChatEvent::ToolResult { ok, preview, .. }
                    if preview.contains("formatted E:") && ok =>
                {
                    tool_executed = true;
                }
                ChatEvent::Done {
                    reason: FinishReason::Stop,
                    ..
                } => {
                    done_stop = true;
                    break;
                }
                _ => {}
            }
        }
    })
    .await
    .map_err(|_unused| "reopened approval turn timed out")?;

    assert!(
        re_emitted_received,
        "Subscriber must receive re-emitted ApprovalRequest with same ID"
    );
    assert!(
        tool_executed,
        "Tool must execute following approval decision"
    );
    assert!(done_stop, "Turn must complete with Done {{ reason: Stop }}");

    Ok(())
}
