// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end integration test for multi-step `ReAct` agent loops in `ChatApp`.
#![cfg(test)]

use std::{
    error::Error,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, GenerationHandle, InferenceBackend,
    NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    ApprovalDecision, ChatApp, ChatConfig, ConversationStore, DEFAULT_MODEL_NAME, ModelStatus,
    PresetId, UserInput, events::ChatEvent,
};

const TEST_FILE_NAME: &str = "test.txt";
const INITIAL_CONTENT: &str = "hello world\n";
const EXPECTED_CONTENT: &str = "greetings world\n";
const FINAL_SUMMARY_TEXT: &str = "I have replaced hello with greetings in test.txt.";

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
        }
    }

    fn push_response(&self, events: Vec<TokenEvent>) {
        let mut guard = match self.responses.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push(events);
    }

    fn request_count(&self) -> usize {
        self.recorded_requests.lock().map_or(0, |r| r.len())
    }
}

#[derive(Debug)]
struct MockGenerationHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for MockGenerationHandle {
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

impl InferenceBackend for MockInferenceBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let mut rec = match self.recorded_requests.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        rec.push(req.clone());
        drop(rec);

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
            let mut guard = self
                .responses
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.is_empty() {
                vec![
                    TokenEvent::Content("Fallback final response".to_owned()),
                    TokenEvent::Finish,
                ]
            } else {
                guard.remove(0)
            }
        };

        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockGenerationHandle {
                events: events.into_iter(),
                aborted: Arc::new(AtomicBool::new(false)),
            });
            Ok(handle)
        })
    }

    fn create_yield_handler(
        &self,
        _session_id: &flm_agent::SessionId,
    ) -> Option<Arc<dyn flm_agent::YieldHandler>> {
        None
    }
}

async fn open_test_app(
    cfg: ChatConfig,
    backend: Arc<MockInferenceBackend>,
) -> Result<ChatApp, Box<dyn Error>> {
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok(app)
}

#[tokio::test]
async fn test_multi_step_agent_turn_read_edit_summary() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-multistep")?;
    let test_file_path = temp_dir.path().join(TEST_FILE_NAME);
    std::fs::write(&test_file_path, INITIAL_CONTENT)?;

    let backend = Arc::new(MockInferenceBackend::new());

    // Step 1: Model calls file_read to inspect the file
    backend.push_response(vec![
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{TEST_FILE_NAME}\"}}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]);

    // Step 2: Model calls edit_file to replace "hello" with "greetings"
    backend.push_response(vec![
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"edit_file\", \"arguments\": {{\"path\": \"{TEST_FILE_NAME}\", \"old_str\": \"hello\", \"new_str\": \"greetings\"}}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]);

    // Step 3: Model finishes without tool calls, providing the final summary
    backend.push_response(vec![
        TokenEvent::Content(FINAL_SUMMARY_TEXT.to_owned()),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = temp_dir.path().to_string_lossy().to_string();

    let app = Box::pin(open_test_app(cfg, backend.clone())).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text("Please replace hello with greetings in test.txt"),
        )
        .await?;

    let mut read_tool_seen = false;
    let mut edit_tool_seen = false;
    let mut read_tool_result_seen = false;
    let mut edit_tool_result_seen = false;
    let mut edit_approval_handled = false;
    let mut final_delta_seen = false;
    let mut turn_completed = false;

    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ToolCall { ref name, .. } => {
                if name.as_str() == "file_read" {
                    read_tool_seen = true;
                } else if name.as_str() == "edit_file" {
                    edit_tool_seen = true;
                }
            }
            ChatEvent::ToolResult {
                ok, ref preview, ..
            } => {
                if preview.contains("bytes_read") && ok {
                    read_tool_result_seen = true;
                }
                if preview.contains("bytes_written") && ok {
                    edit_tool_result_seen = true;
                }
            }
            ChatEvent::ApprovalRequest { id, ref tool, .. } if tool.as_str() == "edit_file" => {
                edit_approval_handled = true;
                app.respond_to_approval(id, ApprovalDecision::AllowOnce)
                    .await?;
            }
            ChatEvent::Delta { ref text } if text.contains("replaced hello with greetings") => {
                final_delta_seen = true;
            }
            ChatEvent::Done { .. } => {
                turn_completed = true;
            }
            _ => {}
        }
    }

    // Verify all 3 steps completed in a single ChatApp::send invocation
    assert!(
        read_tool_seen,
        "file_read tool call must be observed in turn stream"
    );
    assert!(
        read_tool_result_seen,
        "file_read tool result must be observed in turn stream"
    );
    assert!(
        edit_tool_seen,
        "edit_file tool call must be observed in turn stream"
    );
    assert!(
        edit_tool_result_seen,
        "edit_file tool result must be observed in turn stream"
    );
    assert!(edit_approval_handled, "edit_file approval must be handled");
    assert!(
        final_delta_seen,
        "final summary delta must be observed in turn stream"
    );
    assert!(turn_completed, "turn must complete with Done event");

    // Verify disk content was mutated by the edit_file tool
    let on_disk_content = std::fs::read_to_string(&test_file_path)?;
    assert_eq!(
        on_disk_content, EXPECTED_CONTENT,
        "file content on disk must be updated by edit_file"
    );

    // Verify backend received 3 generate requests (3 ReAct steps)
    assert_eq!(
        backend.request_count(),
        3,
        "backend must receive exactly 3 generate requests in multi-step turn"
    );

    // Verify conversation tree state
    let tree = app.get_conversation(&conv_id).await?;
    let active_path = tree.path_to_cursor();
    assert!(
        active_path.len() >= 2,
        "active path must have user and assistant messages"
    );
    let asst_msg = active_path.last().ok_or("missing assistant message")?;
    assert_eq!(asst_msg.message.role, flm_agent::Role::Assistant);
    let full_content = asst_msg.content_text();
    assert!(
        full_content.contains(FINAL_SUMMARY_TEXT),
        "assistant message must contain final summary text"
    );

    // Drop app so redb database file lock is released
    drop(app);
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    // Verify durability in RedbTrajectoryStore
    let redb_store = flm_chat::redb_store::RedbTrajectoryStore::open(temp_dir.path()).await?;
    let stored_events = redb_store.load_events(&conv_id).await?;
    let stored_tool_calls: std::collections::HashSet<String> = stored_events
        .iter()
        .filter_map(|r| match &r.event {
            ChatEvent::ToolCall { id, .. } => Some(id.to_string()),
            _ => None,
        })
        .collect();
    assert_eq!(
        stored_tool_calls.len(),
        2,
        "RedbTrajectoryStore must record both distinct tool calls"
    );
    let stored_tool_results = stored_events
        .iter()
        .filter(|r| matches!(r.event, ChatEvent::ToolResult { .. }))
        .count();
    assert_eq!(
        stored_tool_results, 2,
        "RedbTrajectoryStore must record both tool results"
    );

    Ok(())
}
