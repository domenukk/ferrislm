// verification-level: V2
#![forbid(unsafe_code)]
//! Integration tests for user-control correctness in `ChatApp` turns:
//!
//! - A resumed turn re-applies the durable checkpoint (partial tokens, seed) only on its
//!   first generation step, never on the steps that follow a tool call.
//! - `ChatApp::stop` unparks a turn that is waiting for an interactive tool approval and
//!   ends it with [`FinishReason::Cancelled`].
//! - `ChatApp::stop` interrupts an in-flight tool dispatch without issuing another
//!   `generate` call.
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
    BackendCaps, ContentPart, GenerateFuture, GenerateRequest, GenerationHandle, InferenceBackend,
    NextEventFuture, TokenCount, TokenEvent, durable::DurableGenerationCheckpoint,
};
use flm_chat::{
    ChatApp, ChatConfig, ConversationId, ConversationTree, DEFAULT_MODEL_NAME, FinishReason,
    InFlightTurnRef, ModelStatus, PresetId, SessionState, TurnExecutionStatus, TurnId, UserInput,
    events::ChatEvent, types::current_timestamp_secs,
};

const TEST_FILE_NAME: &str = "resume_probe.txt";
const TEST_FILE_CONTENT: &str = "resume probe content\n";
const FINAL_TEXT: &str = "Done reading the probe file.";
const RESUME_CONV_ID: &str = "conv_resume_multistep_401";
const RESUME_TURN_ID: &str = "turn_resume_multistep_401";
const RESUME_RUN_ID: &str = "run_resume_multistep_401";
const RESUME_PARTIAL_TEXT: &str = "Let me look at that file. ";
const RESUME_PARTIAL_TOKEN_IDS: [u32; 3] = [11, 22, 33];
const RESUME_SEED: u64 = 0xDEAD_BEEF_0000_0401;
const CHECKPOINT_TIMESTAMP_MS: u64 = 1_726_740_000_000;
/// Upper bound for the whole turn to finish after `stop` was requested.
const STOP_TURN_DEADLINE: Duration = Duration::from_secs(2);
/// Latency budget from `stop` to the `Done` event when a tool is mid-dispatch.
const STOP_DURING_TOOL_BUDGET: Duration = Duration::from_millis(500);
/// Delay between observing the tool call and pressing stop.
const STOP_DELAY: Duration = Duration::from_millis(100);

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
struct ScriptedBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl ScriptedBackend {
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

    fn recorded_requests(&self) -> Vec<GenerateRequest> {
        self.recorded_requests
            .lock()
            .map_or_else(|p| p.into_inner().clone(), |g| g.clone())
    }
}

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

impl InferenceBackend for ScriptedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let mut rec = self
            .recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        rec.push(req);
        drop(rec);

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

        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedHandle {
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

fn tool_call_response(name: &str, args_json: &str) -> Vec<TokenEvent> {
    vec![
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"{name}\", \"arguments\": {args_json}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]
}

async fn open_app(
    temp_dir: &TempDir,
    backend: Arc<ScriptedBackend>,
) -> Result<ChatApp, Box<dyn Error>> {
    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = temp_dir.path().to_string_lossy().to_string();
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok(app)
}

#[tokio::test]
async fn resumed_turn_applies_checkpoint_only_on_first_step() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-resume-multistep")?;

    let backend = Arc::new(ScriptedBackend::new(vec![
        tool_call_response("calculator", "{\"expression\": \"6 * 7\"}"),
        vec![
            TokenEvent::Content(FINAL_TEXT.to_owned()),
            TokenEvent::Finish,
        ],
    ]));
    let app = Box::pin(open_app(&temp_dir, Arc::clone(&backend))).await?;

    let conv_id = ConversationId::new(RESUME_CONV_ID);
    let turn_id = TurnId::new(RESUME_TURN_ID);
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    tree.append_user_message("What is 6 * 7?".to_owned(), Vec::new())?;
    let asst_msg_id = tree.append_assistant_placeholder(Some(DEFAULT_MODEL_NAME.to_owned()))?;
    if let Some(node) = tree.nodes.get_mut(&asst_msg_id) {
        node.execution_status = Some(TurnExecutionStatus::Streaming);
        node.message
            .content
            .push(ContentPart::Text(RESUME_PARTIAL_TEXT.to_owned()));
    }
    app.save_conversation(&conv_id, tree).await?;

    let checkpoint = DurableGenerationCheckpoint {
        run_id: RESUME_RUN_ID.to_owned(),
        trajectory_id: conv_id.as_str().to_owned(),
        turn_index: 0,
        model_id: DEFAULT_MODEL_NAME.to_owned(),
        committed_token_count: RESUME_PARTIAL_TOKEN_IDS.len(),
        partial_assistant_text: RESUME_PARTIAL_TEXT.to_owned(),
        partial_thinking_text: String::new(),
        radix_kv_snapshot_id: String::new(),
        rng_seed_state: RESUME_SEED,
        partial_token_ids: RESUME_PARTIAL_TOKEN_IDS.to_vec(),
        checkpointed_at_ms: CHECKPOINT_TIMESTAMP_MS,
    };
    app.put_checkpoint(turn_id.as_str(), &checkpoint).await?;
    app.put_session_state(&SessionState {
        active_conversation_id: Some(conv_id.clone()),
        scroll_anchor: None,
        composer_draft: String::new(),
        backlog: Vec::new(),
        model_override: None,
        session_mode_override: None,
        workbench_layout: None,
        in_flight: Some(InFlightTurnRef::new(
            conv_id.clone(),
            turn_id.clone(),
            current_timestamp_secs(),
        )),
        workspace_context: None,
        ..Default::default()
    })
    .await?;

    let mut resumed = app.resume_in_flight_turns().await?;
    assert_eq!(resumed.len(), 1, "exactly one in-flight turn resumed");
    let mut resumed_turn = resumed.remove(0);

    let mut tool_result_ok = false;
    let mut done_reason = None;
    while let Some(ev) = resumed_turn.stream.next().await {
        match ev {
            ChatEvent::ToolResult { ok, .. } => tool_result_ok = ok,
            ChatEvent::Done { reason, .. } => done_reason = Some(reason),
            _ => {}
        }
    }
    assert!(tool_result_ok, "calculator must succeed on the first step");
    assert_eq!(done_reason, Some(FinishReason::Stop));

    let requests = backend.recorded_requests();
    assert_eq!(
        requests.len(),
        2,
        "one resumed step plus one post-tool step"
    );
    assert_eq!(
        requests[0].partial_token_ids.as_deref(),
        Some(&RESUME_PARTIAL_TOKEN_IDS[..]),
        "first step must resume from the checkpointed partial tokens"
    );
    assert_eq!(requests[0].seed, Some(RESUME_SEED));
    assert_eq!(
        requests[1].partial_token_ids, None,
        "step after a tool call must not be seeded with stale partial tokens"
    );
    assert_eq!(
        requests[1].seed, None,
        "step after a tool call must not carry the checkpoint seed override"
    );
    Ok(())
}

#[tokio::test]
async fn stop_while_waiting_for_approval_ends_turn_cancelled() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-stop-approval")?;
    std::fs::write(temp_dir.path().join(TEST_FILE_NAME), TEST_FILE_CONTENT)?;
    let backend = Arc::new(ScriptedBackend::new(vec![tool_call_response(
        "edit_file",
        &format!(
            "{{\"path\": \"{TEST_FILE_NAME}\", \"old_str\": \"probe\", \"new_str\": \"changed\"}}"
        ),
    )]));
    let app = Box::pin(open_app(&temp_dir, Arc::clone(&backend))).await?;
    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app
        .send(conv_id, UserInput::text("Edit the probe file."))
        .await?;

    let outcome = tokio::time::timeout(STOP_TURN_DEADLINE, async {
        let mut turn_id = None;
        let mut approval_seen = false;
        let mut done_reason = None;
        while let Some(ev) = stream.next().await {
            match ev {
                ChatEvent::TurnStarted { turn, .. } => turn_id = Some(turn),
                ChatEvent::ApprovalRequest { .. } => {
                    approval_seen = true;
                    let turn = turn_id.clone().ok_or("TurnStarted must precede approval")?;
                    app.stop(turn).await?;
                }
                ChatEvent::Done { reason, .. } => done_reason = Some(reason),
                _ => {}
            }
        }
        Ok::<_, Box<dyn Error>>((approval_seen, done_reason))
    })
    .await
    .map_err(|err| format!("turn did not finish after stop while parked on approval: {err}"))??;

    assert!(outcome.0, "approval request must have been emitted");
    assert_eq!(outcome.1, Some(FinishReason::Cancelled));
    assert_eq!(
        backend.recorded_requests().len(),
        1,
        "no further generate call may follow a stop"
    );
    Ok(())
}

#[tokio::test]
async fn stop_during_tool_dispatch_cancels_without_second_generate() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-stop-tool")?;
    // `ask_question` is a pure (auto-approved) tool that blocks until a user answers; with no
    // answer it behaves like a tool that never returns, so only cancellation can end it.
    let backend = Arc::new(ScriptedBackend::new(vec![tool_call_response(
        "ask_question",
        "{\"question\": \"Which one?\", \"options\": [\"a\", \"b\"]}",
    )]));
    let app = Box::pin(open_app(&temp_dir, Arc::clone(&backend))).await?;
    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app.send(conv_id, UserInput::text("Ask me.")).await?;

    let outcome = tokio::time::timeout(STOP_TURN_DEADLINE, async {
        let mut turn_id = None;
        let mut stop_at = None;
        let mut tool_result = None;
        let mut done = None;
        while let Some(ev) = stream.next().await {
            match ev {
                ChatEvent::TurnStarted { turn, .. } => turn_id = Some(turn),
                ChatEvent::ToolCall { .. } if stop_at.is_none() => {
                    tokio::time::sleep(STOP_DELAY).await;
                    let turn = turn_id
                        .clone()
                        .ok_or("TurnStarted must precede tool call")?;
                    app.stop(turn).await?;
                    stop_at = Some(Instant::now());
                }
                ChatEvent::ToolResult { ok, preview, .. } => tool_result = Some((ok, preview)),
                ChatEvent::Done { reason, .. } => {
                    let started = stop_at.ok_or("Done arrived before stop was requested")?;
                    done = Some((reason, started.elapsed()));
                }
                _ => {}
            }
        }
        Ok::<_, Box<dyn Error>>((tool_result, done))
    })
    .await
    .map_err(|err| format!("turn did not finish after stop during tool dispatch: {err}"))??;

    let (tool_result, done) = outcome;
    let (reason, latency) = done.ok_or("missing Done event")?;
    assert_eq!(reason, FinishReason::Cancelled);
    assert!(
        latency < STOP_DURING_TOOL_BUDGET,
        "stop-to-Done latency {latency:?} exceeded {STOP_DURING_TOOL_BUDGET:?}"
    );
    let (ok, preview) = tool_result.ok_or("missing ToolResult event")?;
    assert!(!ok, "cancelled tool must be recorded as failed");
    assert!(
        preview.contains("cancelled"),
        "tool result preview must state cancellation, got: {preview}"
    );
    assert_eq!(
        backend.recorded_requests().len(),
        1,
        "exactly one generate call: stop during tool must not prefill again"
    );
    Ok(())
}
