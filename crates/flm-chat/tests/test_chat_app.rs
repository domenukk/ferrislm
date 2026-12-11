// verification-level: V5
//! End-to-end integration tests for `ChatApp` façade (L17.1-L17.5).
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
    BackendCaps, GenerateFuture, GenerateRequest, GenerationHandle, InferenceBackend,
    NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    ApprovalDecision, ChatApp, ChatConfig, ChatError, DEFAULT_MODEL_NAME, ExportFormat,
    FinishReason, ModelStatus, Page, PresetId, UserInput, events::ChatEvent,
    export::import_from_jsonl,
};

async fn open_test_app(
    cfg: ChatConfig,
    backend: Arc<MockInferenceBackend>,
) -> Result<ChatApp, Box<dyn Error>> {
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok(app)
}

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
                "failed to remove temp dir in test teardown: {e}"
            );
        }
    }
}

#[derive(Debug, Clone)]
struct MockInferenceBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
    event_delay_ms: Arc<Mutex<u64>>,
}

impl MockInferenceBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(Vec::new())),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
            event_delay_ms: Arc::new(Mutex::new(0)),
        }
    }

    fn push_response(&self, events: Vec<TokenEvent>) {
        match self.responses.lock() {
            Ok(mut guard) => guard.push(events),
            Err(e) => tracing::warn!("poisoned responses lock in push_response: {e}"),
        }
    }

    fn recorded_requests(&self) -> Vec<GenerateRequest> {
        match self.recorded_requests.lock() {
            Ok(guard) => guard.clone(),
            Err(e) => {
                tracing::warn!("poisoned recorded_requests lock: {e}");
                Vec::new()
            }
        }
    }

    fn set_delay_ms(&self, delay: u64) {
        match self.event_delay_ms.lock() {
            Ok(mut guard) => *guard = delay,
            Err(e) => tracing::warn!("poisoned event_delay_ms lock in set_delay_ms: {e}"),
        }
    }
}

#[derive(Debug)]
struct MockGenerationHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
    delay_ms: u64,
}

impl GenerationHandle for MockGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            if self.delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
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

impl InferenceBackend for MockInferenceBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        match self.recorded_requests.lock() {
            Ok(mut rec) => {
                rec.push(req.clone());
            }
            Err(e) => {
                let mut rec = e.into_inner();
                rec.push(req.clone());
            }
        }

        let is_title_prompt = req
            .messages
            .first()
            .and_then(|m| m.content.first())
            .is_some_and(|p| match p {
                flm_agent::ContentPart::Text(t) => {
                    t.contains(concat!("Summarize the following", " initial user request"))
                }
                _ => false,
            });

        let events = if is_title_prompt {
            vec![
                TokenEvent::Content("Mock Conversation Title".to_owned()),
                TokenEvent::Finish,
            ]
        } else {
            match self.responses.lock() {
                Ok(mut guard) => {
                    if guard.is_empty() {
                        vec![
                            TokenEvent::Content("Hello from Flm mock backend!".to_owned()),
                            TokenEvent::Finish,
                        ]
                    } else {
                        guard.remove(0)
                    }
                }
                Err(e) => {
                    tracing::warn!("poisoned responses lock in generate: {e}");
                    vec![TokenEvent::Finish]
                }
            }
        };

        let delay_ms = match self.event_delay_ms.lock() {
            Ok(guard) => *guard,
            Err(e) => {
                tracing::warn!("poisoned event_delay_ms lock in generate: {e}");
                0
            }
        };

        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockGenerationHandle {
                events: events.into_iter(),
                aborted: Arc::new(AtomicBool::new(false)),
                delay_ms,
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_chat_app_lifecycle_linear_send() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-test-linear")?;
    let backend = Arc::new(MockInferenceBackend::new());
    backend.push_response(vec![
        TokenEvent::Reasoning("Reasoning about greeting...".to_owned()),
        TokenEvent::Content("Hello there, user!".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = Box::pin(open_test_app(cfg, backend)).await?;

    assert!(app.capabilities().supports_reasoning);

    let initial_convs = app.conversations(Page::default()).await?;
    assert_eq!(initial_convs.len(), 0);

    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app.send(conv_id.clone(), UserInput::text("Hi!")).await?;

    let mut received_events = Vec::new();
    while let Some(event) = stream.next().await {
        received_events.push(event);
    }

    assert_ne!(received_events.len(), 0);
    assert!(matches!(
        received_events.first(),
        Some(ChatEvent::TurnStarted { .. })
    ));
    assert!(
        received_events
            .iter()
            .any(|e| matches!(e, ChatEvent::Reasoning { .. }))
    );
    assert!(
        received_events
            .iter()
            .any(|e| matches!(e, ChatEvent::Delta { .. }))
    );
    assert!(matches!(
        received_events.last(),
        Some(ChatEvent::Done {
            reason: FinishReason::Stop,
            ..
        })
    ));

    // Verify tree state
    let tree = app.get_conversation(&conv_id).await?;
    assert_eq!(tree.total_message_count(), 2);
    let messages = tree.active_messages();
    assert_eq!(messages.len(), 2);

    let convs_after = app.conversations(Page::default()).await?;
    assert_eq!(convs_after.len(), 1);
    assert_eq!(convs_after.first().map(|c| &c.id), Some(&conv_id));
    Ok(())
}

#[tokio::test]
async fn test_chat_app_regenerate_assistant_message() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-test-regen")?;
    let backend = Arc::new(MockInferenceBackend::new());
    backend.push_response(vec![
        TokenEvent::Content("Original response".to_owned()),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Content("Regenerated alternate response".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = Box::pin(open_test_app(cfg, backend)).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    // 1. Initial turn
    let mut stream1 = app
        .send(conv_id.clone(), UserInput::text("Write code"))
        .await?;
    let mut orig_asst_id = None;
    while let Some(ev) = stream1.next().await {
        if let ChatEvent::TurnStarted { message, .. } = ev {
            orig_asst_id = Some(message);
        }
    }
    let orig_asst = orig_asst_id.ok_or("missing orig asst id")?;

    // 2. Regenerate
    let mut stream2 = app.regenerate(conv_id.clone(), orig_asst.clone()).await?;
    let mut new_asst_id = None;
    while let Some(ev) = stream2.next().await {
        if let ChatEvent::TurnStarted { message, .. } = ev {
            new_asst_id = Some(message);
        }
    }
    let new_asst = new_asst_id.ok_or("missing new asst id")?;
    assert_ne!(orig_asst, new_asst);

    let tree = app.get_conversation(&conv_id).await?;
    assert_eq!(tree.total_message_count(), 3); // 1 user + 2 assistant siblings

    let (orig_idx, orig_total) = tree.sibling_info(&orig_asst)?;
    assert_eq!(orig_idx, 1);
    assert_eq!(orig_total, 2);

    let (new_idx, new_total) = tree.sibling_info(&new_asst)?;
    assert_eq!(new_idx, 2);
    assert_eq!(new_total, 2);
    Ok(())
}

#[tokio::test]
async fn test_chat_app_edit_and_branch_user_message() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-test-edit")?;
    let backend = Arc::new(MockInferenceBackend::new());
    backend.push_response(vec![
        TokenEvent::Content("Response to prompt 1".to_owned()),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Content("Response to edited prompt 2".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = Box::pin(open_test_app(cfg, backend)).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream1 = app
        .send(conv_id.clone(), UserInput::text("Original prompt"))
        .await?;
    while let Some(ev) = stream1.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let tree_before = app.get_conversation(&conv_id).await?;
    let user_msg_id = tree_before.root.ok_or("missing root user msg")?;

    let mut stream2 = app
        .edit_and_branch(
            conv_id.clone(),
            user_msg_id.clone(),
            "Edited prompt".to_owned(),
        )
        .await?;
    while let Some(ev) = stream2.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let tree_after = app.get_conversation(&conv_id).await?;
    assert_eq!(tree_after.total_message_count(), 4); // 2 user branches + 2 assistant nodes

    let (user_idx, user_tot) = tree_after.sibling_info(&user_msg_id)?;
    assert_eq!(user_idx, 1);
    assert_eq!(user_tot, 2);

    let active_path = tree_after.path_to_cursor();
    assert_eq!(active_path.len(), 2);
    let first_node = active_path.first().ok_or("missing first node")?;
    assert_eq!(first_node.content_text(), "Edited prompt");
    let second_node = active_path.get(1).ok_or("missing second node")?;
    assert_eq!(second_node.content_text(), "Response to edited prompt 2");
    Ok(())
}

#[tokio::test]
async fn test_chat_app_stop_cancellation() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-test-stop")?;
    let backend = Arc::new(MockInferenceBackend::new());
    backend.set_delay_ms(100); // 100ms per event so we can cancel mid-stream
    backend.push_response(vec![
        TokenEvent::Content("Piece 1...".to_owned()),
        TokenEvent::Content("Piece 2...".to_owned()),
        TokenEvent::Content("Piece 3...".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = Box::pin(open_test_app(cfg, backend)).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Slow prompt"))
        .await?;

    let first_ev = stream.next().await.ok_or("missing first event")?;
    let ChatEvent::TurnStarted { turn: turn_id, .. } = first_ev else {
        return Err("expected TurnStarted".into());
    };

    // Cancel turn
    app.stop(turn_id).await?;

    let mut terminal_reason = None;
    while let Some(ev) = stream.next().await {
        if let ChatEvent::Done { reason, .. } = ev {
            terminal_reason = Some(reason);
        }
    }

    assert_eq!(terminal_reason, Some(FinishReason::Cancelled));
    Ok(())
}

#[tokio::test]
async fn test_chat_app_interactive_approval_allow_once() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-test-appr-allow")?;
    let backend = Arc::new(MockInferenceBackend::new());

    backend.push_response(vec![
        TokenEvent::Content(
            "<tool_call>{\"name\": \"memory_put\", \"arguments\": {\"key\": \"city\", \"value\": \"Zurich\"}}</tool_call>"
                .to_owned(),
        ),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = Box::pin(open_test_app(cfg, backend)).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Save city"))
        .await?;
    let mut approval_seen = false;
    let mut tool_result_seen = false;

    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ApprovalRequest { id, tool, .. } => {
                assert_eq!(tool.as_str(), "memory_put");
                approval_seen = true;
                app.respond_to_approval(id, ApprovalDecision::AllowOnce)
                    .await?;
            }
            ChatEvent::ToolResult { ok, .. } => {
                assert!(ok);
                tool_result_seen = true;
            }
            _ => {}
        }
    }

    assert!(approval_seen);
    assert!(tool_result_seen);
    Ok(())
}

#[tokio::test]
async fn test_chat_app_interactive_approval_deny() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-test-appr-deny")?;
    let backend = Arc::new(MockInferenceBackend::new());

    backend.push_response(vec![
        TokenEvent::Content(
            "<tool_call>{\"name\": \"memory_put\", \"arguments\": {\"key\": \"secret\", \"value\": \"999\"}}</tool_call>"
                .to_owned(),
        ),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = Box::pin(open_test_app(cfg, backend)).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Save secret"))
        .await?;
    let mut denied_error_seen = false;

    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ApprovalRequest { id, .. } => {
                app.respond_to_approval(id, ApprovalDecision::Deny).await?;
            }
            ChatEvent::Error(ChatError::ToolDenied { tool }) => {
                assert_eq!(tool.as_str(), "memory_put");
                denied_error_seen = true;
            }
            _ => {}
        }
    }

    assert!(denied_error_seen);
    Ok(())
}

#[tokio::test]
async fn test_chat_app_export_json_and_markdown() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-test-export")?;
    let backend = Arc::new(MockInferenceBackend::new());
    backend.push_response(vec![
        TokenEvent::Content("Exportable answer 1".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = Box::pin(open_test_app(cfg, backend)).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Question for export"))
        .await?;
    while let Some(ev) = stream.next().await {
        assert_ne!(ev.event_type(), "");
    }

    // Export canonical .flm.jsonl trajectory and re-import it losslessly.
    let jsonl_bytes = app.export(conv_id.clone(), ExportFormat::Jsonl).await?;
    let imported = import_from_jsonl(&jsonl_bytes)?;
    assert!(imported.report.is_lossless());
    assert_eq!(imported.tree.conversation_id, conv_id);
    assert_eq!(imported.tree.total_message_count(), 2);

    // Export Markdown
    let md_bytes = app.export(conv_id.clone(), ExportFormat::Markdown).await?;
    let md_str = std::str::from_utf8(&md_bytes)?;
    assert!(md_str.contains("Question for export"));
    assert!(md_str.contains("Exportable answer 1"));
    Ok(())
}

#[tokio::test]
async fn test_chat_app_delete_and_pagination() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-test-del-page")?;
    let backend = Arc::new(MockInferenceBackend::new());
    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = Box::pin(open_test_app(cfg, backend)).await?;

    let mut created_ids = Vec::new();
    for _ in 0..5 {
        let id = app.create(PresetId::assistant()).await?;
        created_ids.push(id);
    }

    let all_convs = app
        .conversations(Page {
            offset: 0,
            limit: 10,
        })
        .await?;
    assert_eq!(all_convs.len(), 5);

    let page1 = app
        .conversations(Page {
            offset: 0,
            limit: 2,
        })
        .await?;
    assert_eq!(page1.len(), 2);

    let page2 = app
        .conversations(Page {
            offset: 2,
            limit: 2,
        })
        .await?;
    assert_eq!(page2.len(), 2);

    let page3 = app
        .conversations(Page {
            offset: 4,
            limit: 2,
        })
        .await?;
    assert_eq!(page3.len(), 1);

    // Delete one conversation
    let target = created_ids.first().ok_or("missing first id")?;
    app.delete_conversation(target).await?;

    let remaining = app.conversations(Page::default()).await?;
    assert_eq!(remaining.len(), 4);
    assert!(!remaining.iter().any(|c| c.id == *target));

    assert!(matches!(
        app.get_conversation(target).await,
        Err(ChatError::ConversationNotFound { .. })
    ));
    Ok(())
}

#[tokio::test]
async fn test_chat_app_actor_multi_threaded_concurrency() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-test-concurrency")?;
    let backend = Arc::new(MockInferenceBackend::new());
    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = Box::pin(open_test_app(cfg, backend)).await?;

    let mut handles = Vec::new();
    for task_idx in 0..10 {
        let app_clone = app.clone();
        let handle = tokio::spawn(async move {
            let id = app_clone
                .create(PresetId::assistant())
                .await
                .map_err(|e| format!("{e}"))?;
            let mut stream = app_clone
                .send(
                    id.clone(),
                    UserInput::text(format!("Concurrent task {task_idx}")),
                )
                .await
                .map_err(|e| format!("{e}"))?;
            while let Some(ev) = stream.next().await {
                assert_ne!(ev.event_type(), "");
            }
            Ok::<_, String>(id)
        });
        handles.push(handle);
    }

    let mut finished_ids = Vec::new();
    for handle in handles {
        let id = handle.await??;
        finished_ids.push(id);
    }

    assert_eq!(finished_ids.len(), 10);

    let all_convs = app
        .conversations(Page {
            offset: 0,
            limit: 50,
        })
        .await?;
    assert_eq!(all_convs.len(), 10);
    Ok(())
}

#[tokio::test]
async fn test_chat_app_session_id_multi_turn_reuse() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-test-session-id")?;
    let backend = Arc::new(MockInferenceBackend::new());
    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = Box::pin(open_test_app(cfg, Arc::clone(&backend))).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    // Turn 1
    let mut stream1 = app
        .send(conv_id.clone(), UserInput::text("First turn user query"))
        .await?;
    while let Some(ev) = stream1.next().await {
        assert_ne!(ev.event_type(), "");
    }

    // Turn 2
    let mut stream2 = app
        .send(conv_id.clone(), UserInput::text("Second turn follow-up"))
        .await?;
    while let Some(ev) = stream2.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let reqs = backend.recorded_requests();
    assert!(!reqs.is_empty());

    let preset = app
        .presets()
        .read()
        .await
        .get(&PresetId::new(flm_chat::PRESET_NAME_ASSISTANT))
        .cloned()
        .unwrap();
    let fingerprint = preset.fingerprint(backend.caps().execution_path.as_str());
    let expected_turn_session = format!(
        "{}:{}:{}",
        conv_id.as_str(),
        flm_chat::INITIAL_ROOT_BRANCH_ID,
        fingerprint
    );

    let turn_reqs: Vec<&GenerateRequest> = reqs
        .iter()
        .filter(|r| {
            r.session_id
                .as_deref()
                .is_some_and(|s| s.starts_with(conv_id.as_str()))
        })
        .collect();

    assert_eq!(turn_reqs.len(), 2);
    for req in turn_reqs {
        assert_eq!(
            req.session_id.as_deref(),
            Some(expected_turn_session.as_str())
        );
    }

    Ok(())
}

#[tokio::test]
async fn test_chat_app_per_turn_thinking_override() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-app-test-thinking-override")?;
    let backend = Arc::new(MockInferenceBackend::new());

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let app = Box::pin(open_test_app(cfg, Arc::clone(&backend))).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    // Default assistant preset has thinking_enabled = false

    // Turn 1: override to true
    let mut ui1 = UserInput::text("Thinking turn");
    ui1.enable_thinking = Some(true);
    let mut stream1 = app.send(conv_id.clone(), ui1).await?;
    while let Some(ev) = stream1.next().await {
        assert_ne!(ev.event_type(), "");
    }

    // Turn 2: override to false
    let mut ui2 = UserInput::text("No thinking turn");
    ui2.enable_thinking = Some(false);
    let mut stream2 = app.send(conv_id.clone(), ui2).await?;
    while let Some(ev) = stream2.next().await {
        assert_ne!(ev.event_type(), "");
    }

    // Turn 3: implicitly inherit (false)
    let ui3 = UserInput::text("Default thinking turn");
    let mut stream3 = app.send(conv_id.clone(), ui3).await?;
    while let Some(ev) = stream3.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let reqs = backend.recorded_requests();
    assert_eq!(reqs.len(), 3);

    // Assert that the override flags map to GenerateRequest (Turn 3 inherits sticky Auto -> false)
    assert_eq!(reqs[0].enable_thinking, Some(true));
    assert_eq!(reqs[1].enable_thinking, Some(false));
    // Turn 3 inherits the sticky choice from turn 2 and sends it explicitly, so a reasoning
    // backend's default can never silently re-enable thinking.
    assert_eq!(reqs[2].enable_thinking, Some(false));

    Ok(())
}
