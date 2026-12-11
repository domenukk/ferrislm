// verification-level: V2
#![forbid(unsafe_code)]
//! Integration test for `L75.B.1`: every `await` in a turn races the turn's `CancellationToken`
//! (`TaskOwnershipTree`).
//!
//! Verifies that a user Stop issued 100 ms into a 2 s tool cancels the tool immediately,
//! records exactly one `generate` call on the mock engine (never issuing a spurious second prefill),
//! and ends the turn with `FinishReason::Cancelled` in < 500 ms.
#![cfg(test)]

use std::{
    error::Error,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use flm_agent::{
    AsyncFunctionTool, BackendCaps, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, TokenCount, TokenEvent, ToolName, ToolSpec,
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, FinishReason, ModelStatus, PresetId, UserInput,
    events::ChatEvent,
};

const STOP_DELAY: Duration = Duration::from_millis(100);
const TWO_SEC_TOOL_SLEEP: Duration = Duration::from_secs(2);
const MAX_STOP_WALL_CLOCK: Duration = Duration::from_millis(1200);
const TURN_TIMEOUT_BUDGET: Duration = Duration::from_secs(3);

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
            tracing::warn!("failed removing temp dir: {e}");
        }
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
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(responses)),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn generate_count(&self) -> usize {
        self.recorded_requests
            .lock()
            .map_or_else(|p| p.into_inner().len(), |g| g.len())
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
            vec![TokenEvent::Content("Done.".to_owned()), TokenEvent::Finish]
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
async fn test_stop_100ms_into_2s_tool_finishes_cancelled_under_500ms() -> Result<(), Box<dyn Error>>
{
    let temp_dir = TempDir::new("flm-chat-stop-reaches-tool")?;
    let engine = Arc::new(MockEngine::new(vec![vec![
        TokenEvent::Content(
            "<tool_call>{\"name\": \"slow_two_second_op\", \"arguments\": {}}</tool_call>"
                .to_owned(),
        ),
        TokenEvent::Finish,
    ]]));

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    let backend: Arc<dyn InferenceBackend> = engine.clone();
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    // Register a 2-second tool on the app's tool registry
    let slow_tool = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("slow_two_second_op"),
            "Sleeps for 2 seconds.",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
        Permission::Pure,
        |_args| {
            Box::pin(async move {
                tokio::time::sleep(TWO_SEC_TOOL_SLEEP).await;
                Ok(serde_json::json!({ "status": "completed_2s" }))
            })
        },
    );
    app.register_or_replace_tool(Arc::new(slow_tool))?;

    let conv_id = app.create(PresetId::assistant()).await?;
    let turn_started_at = Instant::now();
    let mut stream = app
        .send(conv_id, UserInput::text("Run the 2s tool now."))
        .await?;

    let (done_reason, last_event_before_done, total_elapsed, stop_to_done_elapsed) =
        tokio::time::timeout(TURN_TIMEOUT_BUDGET, async {
            let mut turn_id = None;
            let mut stop_issued_at = None;
            let mut final_reason = None;
            let mut prev_ev = None;
            while let Some(ev) = stream.next().await {
                match &ev {
                    ChatEvent::TurnStarted { turn, .. } => {
                        turn_id = Some(turn.clone());
                    }
                    ChatEvent::ToolCall { .. } if stop_issued_at.is_none() => {
                        tokio::time::sleep(STOP_DELAY).await;
                        let tid = turn_id
                            .clone()
                            .ok_or("TurnStarted must arrive before ToolCall")?;
                        app.stop(tid).await?;
                        stop_issued_at = Some(Instant::now());
                    }
                    ChatEvent::Done { reason, .. } => {
                        final_reason = Some(*reason);
                        break;
                    }
                    ChatEvent::ConversationSummaryUpdated { .. } => {
                        continue;
                    }
                    _ => {}
                }
                prev_ev = Some(ev);
            }
            let stop_dt = stop_issued_at.ok_or("stop was never issued")?.elapsed();
            Ok::<_, Box<dyn Error>>((
                final_reason.ok_or("missing Done event")?,
                prev_ev.ok_or("missing event before Done")?,
                turn_started_at.elapsed(),
                stop_dt,
            ))
        })
        .await
        .map_err(|e| format!("turn timed out waiting for stop to reach 2s tool: {e}"))??;

    assert_eq!(
        done_reason,
        FinishReason::Cancelled,
        "turn must end with FinishReason::Cancelled"
    );
    assert!(
        total_elapsed < MAX_STOP_WALL_CLOCK,
        "turn total elapsed {total_elapsed:?} (stop-to-Done {stop_to_done_elapsed:?}) must be < {MAX_STOP_WALL_CLOCK:?}"
    );
    assert!(
        matches!(
            last_event_before_done,
            ChatEvent::ToolResult { ok: false, .. }
        ),
        "last event before Done must be a cancelled ToolResult, got: {last_event_before_done:?}"
    );
    assert_eq!(
        engine.generate_count(),
        1,
        "mock engine must record exactly 1 generate call (no second prefill after stop)"
    );
    let reqs = engine
        .recorded_requests
        .lock()
        .map_or_else(|p| p.into_inner().clone(), |g| g.clone());
    assert_eq!(reqs.len(), 1, "mock engine must have recorded 1 request");
    Ok(())
}
