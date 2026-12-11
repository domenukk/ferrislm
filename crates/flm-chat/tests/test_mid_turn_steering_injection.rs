// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L90.B.2`: Step-Boundary Mid-Turn Steering Injection
//! (`SteerMode::AfterCurrentTool` / `SteerMode::Interrupt`) via `AgentInbox` (`P0_UserInterrupt`).
#![cfg(test)]

use std::{
    error::Error,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    AsyncFunctionTool, BackendCaps, ContentPart, GenerateFuture, GenerateRequest, GenerationHandle,
    InboxPriorityTier, InferenceBackend, NextEventFuture, Permission, TokenCount, TokenEvent,
    ToolName, ToolSpec,
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, FinishReason, ModelStatus, PresetId, UserInput,
    events::ChatEvent,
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
                TokenEvent::Content("Steered final response.".to_owned()),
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

#[test]
fn test_p0_user_interrupt_priority_tier_constant() {
    assert_eq!(
        InboxPriorityTier::P0_UserInterrupt,
        InboxPriorityTier::P0_PreemptSteering
    );
}

#[tokio::test]
async fn test_after_current_tool_steering_via_agent_inbox_aborts_remaining_wave_and_injects_user_steer()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-mid-turn-steer-after")?;
    let engine = Arc::new(TranscriptEngine::new(vec![
 // Step 1 emits TWO mutating tools in the same wave: tool_one followed by tool_two
        vec![
            TokenEvent::Content(
                "<tool_call>{\"name\": \"tool_one\", \"arguments\": {}}</tool_call>\n<tool_call>{\"name\": \"tool_two\", \"arguments\": {}}</tool_call>"
                    .to_owned(),
            ),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Pivoted after tool_one per user_steer.".to_owned()),
            TokenEvent::Finish,
        ],
    ]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    cfg.agent_config.policy.write_local = flm_agent::Decision::Approve;
    let backend: Arc<dyn InferenceBackend> = engine.clone();
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv_id = app.create(PresetId::assistant()).await?;
    {
        let mut policy = app.policy().write().await;
        let _g1 = policy.grant_for_conversation(
            conv_id.clone(),
            ToolName::new("tool_one"),
            Permission::WriteLocal,
        );
        let _g2 = policy.grant_for_conversation(
            conv_id.clone(),
            ToolName::new("tool_two"),
            Permission::WriteLocal,
        );
    }
    let inbox_for_tool = app.inbox().clone();
    let conv_for_tool = conv_id.as_str().to_owned();

    let tool_one_runs = Arc::new(AtomicUsize::new(0));
    let tool_two_runs = Arc::new(AtomicUsize::new(0));

    let t1_runs = Arc::clone(&tool_one_runs);
    let tool_one = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("tool_one"),
            "First tool in wave; enqueues P0_UserInterrupt (after_current_tool) into AgentInbox while running.",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
        Permission::WriteLocal,
        move |_args| {
            let t1_runs = Arc::clone(&t1_runs);
            let inbox = inbox_for_tool.clone();
            let conv = conv_for_tool.clone();
            Box::pin(async move {
                t1_runs.fetch_add(1, Ordering::SeqCst);
                let _id = inbox.deliver_user_steer(
                    &conv,
                    "after_current_tool",
                    "Abort tool_two and summarize tool_one instead.",
                    1_000,
                );
                tokio::time::sleep(Duration::from_millis(30)).await;
                Ok(serde_json::json!({ "tool_one": "completed_cleanly" }))
            })
        },
    );
    app.register_tool(Arc::new(tool_one))?;

    let t2_runs = Arc::clone(&tool_two_runs);
    let tool_two = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("tool_two"),
            "Second tool in wave; must be aborted when AfterCurrentTool steering triggers.",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
        Permission::WriteLocal,
        move |_args| {
            let t2_runs = Arc::clone(&t2_runs);
            Box::pin(async move {
                t2_runs.fetch_add(1, Ordering::SeqCst);
                Ok(serde_json::json!({ "tool_two": "should_not_run" }))
            })
        },
    );
    app.register_tool(Arc::new(tool_two))?;

    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text("Run tool_one and tool_two."),
        )
        .await?;

    let mut done_reason = None;
    while let Some(ev) = stream.next().await {
        if let ChatEvent::Done { reason, .. } = ev {
            done_reason = Some(reason);
            break;
        }
    }

    assert_eq!(done_reason, Some(FinishReason::Stop));
    assert_eq!(
        tool_one_runs.load(Ordering::SeqCst),
        1,
        "In-flight tool_one must be allowed to complete"
    );
    assert_eq!(
        tool_two_runs.load(Ordering::SeqCst),
        0,
        "Remaining queued tool_two in wave must be aborted on SteerMode::AfterCurrentTool"
    );

    let requests = engine.recorded_requests();
    assert_eq!(
        requests.len(),
        2,
        "Must proceed to next LLM step after steering"
    );
    let step2_transcript = flatten_request_transcript(&requests[1]);
    assert!(
        step2_transcript.contains("<user_steer>")
            && step2_transcript.contains("Abort tool_two and summarize tool_one instead."),
        "Zone 2 of next LLM step must contain <user_steer> observation: {step2_transcript}"
    );
    Ok(())
}

#[tokio::test]
async fn test_interrupt_steering_via_agent_inbox_cancels_active_tool_token_and_injects_user_steer()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-mid-turn-steer-interrupt")?;
    let engine = Arc::new(TranscriptEngine::new(vec![
        vec![
            TokenEvent::Content(
                "<tool_call>{\"name\": \"slow_tool\", \"arguments\": {}}</tool_call>\n<tool_call>{\"name\": \"skipped_tool\", \"arguments\": {}}</tool_call>"
                    .to_owned(),
            ),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("Interrupted slow_tool and pivoted.".to_owned()),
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
    {
        let mut policy = app.policy().write().await;
        let _g1 = policy.grant_for_conversation(
            conv_id.clone(),
            ToolName::new("slow_tool"),
            Permission::WriteLocal,
        );
        let _g2 = policy.grant_for_conversation(
            conv_id.clone(),
            ToolName::new("skipped_tool"),
            Permission::WriteLocal,
        );
    }
    let skipped_runs = Arc::new(AtomicUsize::new(0));

    let slow_tool = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("slow_tool"),
            "Sleeps 2s unless cancelled by SteerMode::Interrupt.",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
        Permission::WriteLocal,
        |_args| {
            Box::pin(async move {
                tokio::time::sleep(Duration::from_secs(2)).await;
                Ok(serde_json::json!({ "slow_tool": "finished" }))
            })
        },
    );
    app.register_tool(Arc::new(slow_tool))?;

    let sk_runs = Arc::clone(&skipped_runs);
    let skipped_tool = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("skipped_tool"),
            "Must not execute after slow_tool is interrupted.",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
        Permission::WriteLocal,
        move |_args| {
            let sk_runs = Arc::clone(&sk_runs);
            Box::pin(async move {
                sk_runs.fetch_add(1, Ordering::SeqCst);
                Ok(serde_json::json!({}))
            })
        },
    );
    app.register_tool(Arc::new(skipped_tool))?;

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Run slow_tool."))
        .await?;

    let mut tool_preview = String::new();
    let mut injected = false;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ToolCall { .. } if !injected => {
                injected = true;
                tokio::time::sleep(Duration::from_millis(40)).await;
                let _id = app.inbox().deliver_user_steer(
                    conv_id.as_str(),
                    "interrupt",
                    "Stop slow_tool immediately and pivot.",
                    2_000,
                );
            }
            ChatEvent::ToolResult { preview, .. } => {
                tool_preview = preview;
            }
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }

    assert!(
        tool_preview.contains("cancelled") && tool_preview.contains("<user_steer>"),
        "Active tool must be cancelled immediately and include <user_steer>: {tool_preview}"
    );
    assert_eq!(
        skipped_runs.load(Ordering::SeqCst),
        0,
        "Remaining tool in wave must be aborted after SteerMode::Interrupt"
    );

    let requests = engine.recorded_requests();
    assert_eq!(requests.len(), 2);
    let step2_transcript = flatten_request_transcript(&requests[1]);
    assert!(
        step2_transcript.contains("<user_steer>")
            && step2_transcript.contains("Stop slow_tool immediately and pivot."),
        "Step 2 Zone 2 must contain <user_steer> observation: {step2_transcript}"
    );
    Ok(())
}
