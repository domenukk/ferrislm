// verification-level: V2
#![forbid(unsafe_code)]
//! Integration tests for `L90.B.1`: Turn Termination, Stop Hook Lifecycle (`HookEvent::TurnEnd`),
//! & Queued Follow-Up Message Drain in `flm-chat` (`turn_exec.rs`) and `flm-agent` (`inbox.rs`).
#![cfg(test)]

use std::{
    error::Error,
    future::Future,
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use flm_agent::{
    AsyncFunctionTool, BackendCaps, ContentPart, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, TokenCount, TokenEvent, ToolName, ToolSpec,
    hooks::{HookEvent, HookHandler, HookOutcome, HookSource},
    inbox::AgentInboxMessage,
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, FinishReason, ModelStatus, PresetId,
    TurnTerminationPoint, UserInput, events::ChatEvent,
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
                TokenEvent::Content("Final fallback response.".to_owned()),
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

struct TurnEndVetoOnceHook {
    calls: Arc<AtomicUsize>,
    veto_reason: String,
}

impl HookHandler for TurnEndVetoOnceHook {
    fn source(&self) -> HookSource {
        HookSource::Project
    }

    fn priority(&self) -> i32 {
        10
    }

    fn id(&self) -> &'static str {
        "test_turn_end_veto_once"
    }

    fn error_policy(&self) -> flm_config::hooks::HookErrorPolicy {
        flm_config::hooks::HookErrorPolicy::FailTurn
    }

    fn handle<'a>(
        &'a self,
        event: &'a HookEvent,
        _payload: &'a str,
    ) -> Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        let is_turn_end = *event == HookEvent::TurnEnd;
        let call_idx = if is_turn_end {
            self.calls.fetch_add(1, Ordering::SeqCst)
        } else {
            usize::MAX
        };
        let reason = self.veto_reason.clone();
        Box::pin(async move {
            if is_turn_end && call_idx == 0 {
                HookOutcome::Block { reason }
            } else {
                HookOutcome::Continue
            }
        })
    }
}

#[test]
fn test_formalized_turn_termination_point_classification() {
    assert_eq!(
        TurnTerminationPoint::classify(false, false, false, false),
        Some(TurnTerminationPoint::StopTokenNoTools)
    );
    assert_eq!(
        TurnTerminationPoint::classify(true, true, false, false),
        Some(TurnTerminationPoint::TerminalToolExecuted)
    );
    assert_eq!(
        TurnTerminationPoint::classify(true, false, true, false),
        Some(TurnTerminationPoint::WaveCompletion)
    );
    assert_eq!(
        TurnTerminationPoint::classify(true, false, false, true),
        Some(TurnTerminationPoint::Cancelled)
    );
    assert_eq!(
        TurnTerminationPoint::classify(true, false, false, false),
        None
    );
}

#[tokio::test]
async fn test_turn_end_stop_hook_continuation_veto_and_terminal_report_to_parent()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-turn-end-veto")?;
    let engine = Arc::new(TranscriptEngine::new(vec![
 // Step 1: emits terminal tool `report_to_parent`
        vec![
            TokenEvent::Content(
                "<tool_call>{\"name\": \"report_to_parent\", \"arguments\": {\"summary\": \"draft done\"}}</tool_call>"
                    .to_owned(),
            ),
            TokenEvent::Finish,
        ],
 // Step 2 (triggered because TurnEnd hook vetoed stop on Step 1!):
        vec![
            TokenEvent::Content("Verified all acceptance checks after TurnEnd veto.".to_owned()),
            TokenEvent::Finish,
        ],
    ]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine.clone();
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let report_tool = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("report_to_parent"),
            "Terminal subagent report tool.",
            serde_json::json!({
                "type": "object",
                "properties": { "summary": { "type": "string" } }
            }),
        ),
        Permission::Pure,
        |args| {
            let owned = args.clone();
            Box::pin(async move { Ok(owned) })
        },
    );
    app.register_tool(Arc::new(report_tool))?;

    let hook_calls = Arc::new(AtomicUsize::new(0));
    app.register_hook(Box::new(TurnEndVetoOnceHook {
        calls: Arc::clone(&hook_calls),
        veto_reason: "VETO_STOP: run final verification before finishing.".to_owned(),
    }))
    .await;

    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Complete subagent task."))
        .await?;

    let mut final_reason = None;
    while let Some(ev) = stream.next().await {
        if let ChatEvent::Done { reason, .. } = ev {
            final_reason = Some(reason);
            break;
        }
    }

    assert_eq!(final_reason, Some(FinishReason::Stop));
    assert_eq!(
        hook_calls.load(Ordering::SeqCst),
        2,
        "HookEvent::TurnEnd must be evaluated at step 1 (vetoing stop) and step 2 (allowing stop)"
    );

    let requests = engine.recorded_requests();
    assert_eq!(
        requests.len(),
        2,
        "TurnEnd continuation veto must force a second LLM generation step before Idle"
    );
    let step2_transcript = flatten_request_transcript(&requests[1]);
    assert!(
        step2_transcript.contains("VETO_STOP: run final verification before finishing."),
        "Step 2 prompt must include the TurnEnd continuation veto message: {step2_transcript}"
    );
    Ok(())
}

#[tokio::test]
async fn test_agent_inbox_queued_followup_message_drained_without_unparking_to_idle()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-inbox-followup")?;
    let engine = Arc::new(TranscriptEngine::new(vec![
        vec![
            TokenEvent::Content("First turn answer.".to_owned()),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Second turn answer to queued follow-up.".to_owned()),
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
    // Pre-deliver a user follow-up message into AgentInbox for this conversation:
    let _msg_id = app.inbox().deliver(
        conv_id.as_str(),
        AgentInboxMessage::UserFollowUpMessage {
            message_id: "followup_001".to_owned(),
            content: "Now explain part two immediately.".to_owned(),
        },
        1_000,
    );
    assert_eq!(app.inbox().pending_count(conv_id.as_str()), 1);

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Explain part one."))
        .await?;

    let mut combined_deltas = String::new();
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text } => combined_deltas.push_str(&text),
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }

    assert_eq!(
        app.inbox().pending_count(conv_id.as_str()),
        0,
        "AgentInbox follow-up message must be drained before transitioning to Idle"
    );
    let requests = engine.recorded_requests();
    assert_eq!(
        requests.len(),
        2,
        "Drained follow-up message from AgentInbox must immediately trigger next generation step without unparking to Idle"
    );
    let second_transcript = flatten_request_transcript(&requests[1]);
    assert!(
        second_transcript.contains("Now explain part two immediately."),
        "Second generation request must contain the drained AgentInbox follow-up message: {second_transcript}"
    );
    assert!(
        combined_deltas.contains("Second turn answer to queued follow-up."),
        "Stream must emit tokens from the chained follow-up turn: {combined_deltas}"
    );
    Ok(())
}
