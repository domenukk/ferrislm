// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L75.B.4`: `TurnControl::Steer { Interrupt | AfterCurrentTool | NextTurn }`.
//!
//! Covers all three steering modes with mock engine transcript assertions:
//! 1. `SteerMode::Interrupt` cancels the current tool call only, delivers `CancelledByUser` plus
//!    a `<user_steer>` block in the tool observation, and continues the turn to step 2.
//! 2. `SteerMode::AfterCurrentTool` lets the current tool finish normally, appends `<user_steer>`
//!    to the observation, and continues to step 2.
//! 3. `SteerMode::NextTurn` persists the prompt to `TABLE_TURN_QUEUE` and automatically drains
//!    and executes it on the next turn when the current turn completes.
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
    AsyncFunctionTool, BackendCaps, ContentPart, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, TokenCount, TokenEvent, ToolName, ToolSpec,
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, FinishReason, ModelStatus, PresetId, SteerMode,
    UserInput, events::ChatEvent,
};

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
            tracing::debug!("temp dir cleanup: {e}");
        }
    }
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
                    out.push('\n');
                }
                ContentPart::ToolResult { output, .. } => {
                    out.push_str(output);
                    out.push('\n');
                }
                _ => {}
            }
        }
    }
    out
}

#[tokio::test]
async fn test_steer_interrupt_cancels_current_tool_and_delivers_user_steer()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-steer-interrupt")?;
    let engine = Arc::new(TranscriptEngine::new(vec![
        vec![
            TokenEvent::Content(
                "<tool_call>{\"name\": \"long_task\", \"arguments\": {}}</tool_call>".to_owned(),
            ),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Acknowledged interrupt steer.".to_owned()),
            TokenEvent::Finish,
        ],
    ]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine.clone();
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let long_task = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("long_task"),
            "Sleeps 2s unless interrupted.",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
        Permission::Pure,
        |_args| {
            Box::pin(async move {
                tokio::time::sleep(Duration::from_secs(2)).await;
                Ok(serde_json::json!({ "completed": true }))
            })
        },
    );
    app.register_tool(Arc::new(long_task))?;

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Start long_task."))
        .await?;

    let mut tool_preview = String::new();
    let mut done_reason = None;
    let mut steered = false;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ToolCall { .. } if !steered => {
                steered = true;
                tokio::time::sleep(Duration::from_millis(80)).await;
                app.steer(
                    conv_id.clone(),
                    "Switch to fast_path instead.".to_owned(),
                    SteerMode::Interrupt,
                )
                .await?;
            }
            ChatEvent::ToolResult { preview, .. } => {
                tool_preview = preview;
            }
            ChatEvent::Done { reason, .. } => {
                done_reason = Some(reason);
                break;
            }
            _ => {}
        }
    }

    assert_eq!(
        done_reason,
        Some(FinishReason::Stop),
        "Interrupt steer cancels only the tool call and completes the turn"
    );
    assert!(
        tool_preview.contains("cancelled") && tool_preview.contains("<user_steer>"),
        "Interrupt tool preview must contain both CancelledByUser observation and <user_steer>: {tool_preview}"
    );
    let requests = engine.recorded_requests();
    assert_eq!(
        requests.len(),
        2,
        "must advance to step 2 after Interrupt steer"
    );
    let step2_transcript = flatten_request_transcript(&requests[1]);
    assert!(
        step2_transcript.contains("Switch to fast_path instead."),
        "step 2 transcript must include the <user_steer> guidance: {step2_transcript}"
    );
    Ok(())
}

#[tokio::test]
async fn test_steer_after_current_tool_and_next_turn_modes() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-steer-after-and-next")?;
    let engine = Arc::new(TranscriptEngine::new(vec![
        vec![
            TokenEvent::Content(
                "<tool_call>{\"name\": \"short_task\", \"arguments\": {}}</tool_call>".to_owned(),
            ),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Completed turn 1 with after-tool steer.".to_owned()),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Completed turn 2 from TABLE_TURN_QUEUE.".to_owned()),
            TokenEvent::Finish,
        ],
    ]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine.clone();
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let short_task = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("short_task"),
            "Sleeps 150ms and returns ok.",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
        Permission::Pure,
        |_args| {
            Box::pin(async move {
                tokio::time::sleep(Duration::from_millis(150)).await;
                Ok(serde_json::json!({ "short_task_done": true }))
            })
        },
    );
    app.register_tool(Arc::new(short_task))?;

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Run short_task."))
        .await?;

    let mut steered = false;
    let mut tool_ok = false;
    let mut tool_preview = String::new();
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ToolCall { .. } if !steered => {
                steered = true;
                tokio::time::sleep(Duration::from_millis(30)).await;
                // 1. Queue AfterCurrentTool observation
                app.steer(
                    conv_id.clone(),
                    "Also verify output checksum.".to_owned(),
                    SteerMode::AfterCurrentTool,
                )
                .await?;
                // 2. Queue NextTurn prompt in TABLE_TURN_QUEUE
                app.steer(
                    conv_id.clone(),
                    "Now summarize the entire session.".to_owned(),
                    SteerMode::NextTurn,
                )
                .await?;
                let durable_queued = app
                    .redb_store()
                    .load_queued_turns_for_conv(&conv_id)
                    .await?;
                assert_eq!(
                    durable_queued.len(),
                    1,
                    "SteerMode::NextTurn must write to TABLE_TURN_QUEUE immediately"
                );
            }
            ChatEvent::ToolResult { ok, preview, .. } => {
                tool_ok = ok;
                tool_preview = preview;
            }
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }

    assert!(
        tool_ok,
        "AfterCurrentTool must allow the running tool to complete normally"
    );
    assert!(
        tool_preview.contains("short_task_done")
            && tool_preview.contains("Also verify output checksum."),
        "AfterCurrentTool must append <user_steer> to the completed tool result: {tool_preview}"
    );

    // Wait briefly for the Rust turn dispatcher to automatically drain TABLE_TURN_QUEUE and run Turn 2
    for _ in 0..40 {
        if engine.recorded_requests().len() >= 3 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let requests = engine.recorded_requests();
    assert_eq!(
        requests.len(),
        3,
        "Rust turn finisher must automatically dequeue and run SteerMode::NextTurn from TABLE_TURN_QUEUE"
    );
    let turn2_transcript = flatten_request_transcript(&requests[2]);
    assert!(
        turn2_transcript.contains("Now summarize the entire session."),
        "Turn 2 transcript must contain the dequeued NextTurn prompt: {turn2_transcript}"
    );
    Ok(())
}
