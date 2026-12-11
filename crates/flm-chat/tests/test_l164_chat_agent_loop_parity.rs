// verification-level: V5
#![forbid(unsafe_code)]
//! Gate R for `L164.F.2`: `flm-chat` turn execution parity with `flm-agent::AgentLoop`:
//! - Malformed `<tool_call>` blocks are parsed via [`flm_agent::parse_tool_calls_outcome`],
//!   inject a `<tool_error>` observation via [`flm_agent::agent_loop::render_malformed_tool_call_observation`],
//!   and continue the turn for bounded retry instead of silently ending the turn.
//! - Duplicate tool calls use [`flm_agent::LoopDetector::check`] (`LoopVerdict::Nudge` before
//!   `Abort`) and advance [`flm_agent::WorkspaceEpoch`] via `note_workspace_mutation()` after
//!   approved mutating tools so post-edit re-reads succeed.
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
    ApprovalDecision, ChatApp, ChatConfig, DEFAULT_MODEL_NAME, ModelStatus, PresetId, UserInput,
    events::ChatEvent,
};

const TEST_FILE_NAME: &str = "test.txt";
const INITIAL_CONTENT: &str = "hello world\n";
const UPDATED_CONTENT: &str = "updated world\n";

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
        let mut guard = self
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push(events);
    }

    fn recorded_requests(&self) -> Vec<GenerateRequest> {
        self.recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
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
        let mut rec = self
            .recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        rec.push(req);
        drop(rec);

        let events = {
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
async fn test_l164_f2_malformed_tool_call_injects_tool_error_observation_and_retries()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-l164-f2-malformed")?;
    let test_file_path = temp_dir.path().join(TEST_FILE_NAME);
    std::fs::write(&test_file_path, INITIAL_CONTENT)?;

    let backend = Arc::new(MockInferenceBackend::new());

    // Step 1: Model emits a malformed <tool_call> where arguments is a string instead of a JSON object
    backend.push_response(vec![
        TokenEvent::Content(
            "<tool_call>{\"name\": \"file_read\", \"arguments\": \"not_an_object\"}</tool_call>"
                .to_owned(),
        ),
        TokenEvent::Finish,
    ]);

    // Step 2: After receiving <tool_error>, model emits a valid file_read call
    backend.push_response(vec![
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{TEST_FILE_NAME}\"}}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]);

    // Step 3: Model finishes with summary
    backend.push_response(vec![
        TokenEvent::Content("Recovered after malformed tool call.".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = temp_dir.path().to_string_lossy().to_string();

    let app = Box::pin(open_test_app(cfg, backend.clone())).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Read test.txt"))
        .await?;

    let mut read_ok_seen = false;
    let mut final_text_seen = false;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ToolResult {
                ok, ref preview, ..
            } if ok && preview.contains("bytes_read") => {
                read_ok_seen = true;
            }
            ChatEvent::Delta { ref text }
                if text.contains("Recovered after malformed tool call.") =>
            {
                final_text_seen = true;
            }
            _ => {}
        }
    }

    let requests = backend.recorded_requests();
    assert_eq!(
        requests.len(),
        3,
        "malformed tool call must not silently end the turn; expected 3 requests (malformed -> retry -> final)"
    );
    let step2_has_tool_error = requests[1].messages.iter().any(|m| {
        m.content.iter().any(|part| match part {
            flm_agent::ContentPart::Text(t) => t.contains("<tool_error"),
            _ => false,
        })
    });
    assert!(
        step2_has_tool_error,
        "Step 2 request messages must include the corrective <tool_error> observation"
    );
    assert!(read_ok_seen, "retried file_read must succeed");
    assert!(final_text_seen, "final recovery text must be emitted");
    Ok(())
}

#[tokio::test]
async fn test_l164_f2_loop_detector_nudge_and_workspace_mutation_epoch_parity()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-l164-f2-loop")?;
    let test_file_path = temp_dir.path().join(TEST_FILE_NAME);
    std::fs::write(&test_file_path, INITIAL_CONTENT)?;

    let backend = Arc::new(MockInferenceBackend::new());
    let read_call = format!(
        "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{TEST_FILE_NAME}\"}}}}</tool_call>"
    );

    // Step 1: Initial file_read call -> Fresh (executes)
    backend.push_response(vec![
        TokenEvent::Content(read_call.clone()),
        TokenEvent::Finish,
    ]);

    // Step 2: Immediate consecutive duplicate file_read call -> triggers LoopVerdict::Nudge
    // (returns <loop_nudge> tool result without aborting the turn)
    backend.push_response(vec![
        TokenEvent::Content(read_call.clone()),
        TokenEvent::Finish,
    ]);

    // Step 3: Model mutates workspace via edit_file -> advances WorkspaceEpoch
    backend.push_response(vec![
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"edit_file\", \"arguments\": {{\"path\": \"{TEST_FILE_NAME}\", \"old_str\": \"hello\", \"new_str\": \"updated\"}}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]);

    // Step 4: Model re-reads test.txt after edit -> allowed as Fresh in the new WorkspaceEpoch!
    backend.push_response(vec![TokenEvent::Content(read_call), TokenEvent::Finish]);

    // Step 5: Model finishes
    backend.push_response(vec![
        TokenEvent::Content("Verified updated file.".to_owned()),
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
            UserInput::text("Read, edit, and re-read test.txt"),
        )
        .await?;

    let mut nudge_results = 0usize;
    let mut successful_reads = 0usize;
    let mut final_seen = false;

    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ApprovalRequest { id, ref tool, .. } if tool.as_str() == "edit_file" => {
                app.respond_to_approval(id, ApprovalDecision::AllowOnce)
                    .await?;
            }
            ChatEvent::ToolResult {
                ok, ref preview, ..
            } => {
                if !ok && preview.contains("<loop_nudge>") {
                    nudge_results += 1;
                } else if ok && preview.contains("bytes_read") {
                    successful_reads += 1;
                }
            }
            ChatEvent::Delta { ref text } if text.contains("Verified updated file.") => {
                final_seen = true;
            }
            _ => {}
        }
    }

    assert_eq!(
        nudge_results, 1,
        "consecutive duplicate file_read before mutation must emit a <loop_nudge> result without aborting"
    );
    assert_eq!(
        successful_reads, 2,
        "1 pre-edit read + 1 post-edit read (after WorkspaceEpoch bump) must both succeed"
    );
    assert_eq!(std::fs::read_to_string(&test_file_path)?, UPDATED_CONTENT);
    assert!(
        final_seen,
        "turn must complete with final summary after post-edit read"
    );
    Ok(())
}

#[tokio::test]
async fn test_l167_c1_mixed_valid_and_malformed_tool_calls_and_unique_run_scoped_ids()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-l167-c1-mixed")?;
    let test_file_path = temp_dir.path().join(TEST_FILE_NAME);
    std::fs::write(&test_file_path, INITIAL_CONTENT)?;

    let backend = Arc::new(MockInferenceBackend::new());

    // Turn 1, Step 1: Model emits BOTH a valid file_read AND a malformed tool_call in the same step
    backend.push_response(vec![
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{TEST_FILE_NAME}\"}}}}</tool_call>\n\
             <tool_call>{{\"name\": \"file_read\", \"arguments\": \"malformed_string\"}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]);

    // Turn 1, Step 2: Model receives both the valid ToolResult AND the <tool_error> observation, then finishes
    backend.push_response(vec![
        TokenEvent::Content("Completed after mixed valid and malformed step.".to_owned()),
        TokenEvent::Finish,
    ]);

    // Turn 2, Step 1: Another valid file_read to verify ToolCallIds do not collide across turns
    backend.push_response(vec![
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{TEST_FILE_NAME}\"}}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Content("Turn 2 complete.".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = temp_dir.path().to_string_lossy().to_string();

    let app = Box::pin(open_test_app(cfg, backend.clone())).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream1 = app
        .send(conv_id.clone(), UserInput::text("Run mixed step"))
        .await?;
    let mut turn1_call_ids = Vec::new();
    let mut read_ok_seen = false;
    while let Some(ev) = stream1.next().await {
        match ev {
            ChatEvent::ToolResult {
                id,
                ok,
                ref preview,
                ..
            } if ok && preview.contains("bytes_read") => {
                read_ok_seen = true;
                turn1_call_ids.push(id);
            }
            _ => {}
        }
    }
    assert!(read_ok_seen, "valid file_read in mixed step must execute");

    let requests = backend.recorded_requests();
    assert_eq!(
        requests.len(),
        2,
        "mixed valid + malformed step must continue to Step 2"
    );
    let step2_has_tool_error = requests[1].messages.iter().any(|m| {
        m.content.iter().any(|part| match part {
            flm_agent::ContentPart::Text(t) => t.contains("<tool_error"),
            _ => false,
        })
    });
    assert!(
        step2_has_tool_error,
        "Step 2 messages must include <tool_error> even when accompanied by a valid tool call in Step 1"
    );

    let mut stream2 = app
        .send(conv_id.clone(), UserInput::text("Run turn 2"))
        .await?;
    let mut turn2_call_ids = Vec::new();
    while let Some(ev) = stream2.next().await {
        if let ChatEvent::ToolResult { id, ok: true, .. } = ev {
            turn2_call_ids.push(id);
        }
    }
    assert_eq!(turn1_call_ids.len(), 1);
    assert_eq!(turn2_call_ids.len(), 1);
    assert_ne!(
        turn1_call_ids[0], turn2_call_ids[0],
        "RunIdScope must generate distinct ToolCallIds across turns (got {:?} vs {:?})",
        turn1_call_ids[0], turn2_call_ids[0]
    );
    Ok(())
}

#[tokio::test]
async fn test_l167_c1_loop_verdict_abort_on_second_call_in_batch_terminates_turn()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-l167-c1-batch-abort")?;
    let test_file_path = temp_dir.path().join(TEST_FILE_NAME);
    std::fs::write(&test_file_path, INITIAL_CONTENT)?;

    let backend = Arc::new(MockInferenceBackend::new());
    let read_call = format!(
        "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{TEST_FILE_NAME}\"}}}}</tool_call>"
    );

    // Step 1: 1st call (Fresh, count=1) + 2nd call in same batch (Nudge, count=2)
    backend.push_response(vec![
        TokenEvent::Content(format!("{read_call}\n{read_call}")),
        TokenEvent::Finish,
    ]);

    // Step 2: Another batch of 2 identical calls:
    // - 1st call in batch -> Nudge (count=3)
    // - 2nd call in batch -> LoopVerdict::Abort (count=4 > MAX_DUPLICATE_TOOL_CALLS=3)
    // Must abort and terminate the turn without issuing a Step 3 request!
    backend.push_response(vec![
        TokenEvent::Content(format!("{read_call}\n{read_call}")),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = temp_dir.path().to_string_lossy().to_string();

    let app = Box::pin(open_test_app(cfg, backend.clone())).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Loop batch test"))
        .await?;

    let mut done_reason = None;
    while let Some(ev) = stream.next().await {
        if let ChatEvent::Done { reason, .. } = ev {
            done_reason = Some(reason);
        }
    }

    let requests = backend.recorded_requests();
    assert_eq!(
        requests.len(),
        2,
        "LoopVerdict::Abort on 2nd call in Step 2 batch must terminate turn without making a 3rd backend request"
    );
    assert_eq!(
        done_reason,
        Some(flm_chat::types::FinishReason::Length),
        "Turn terminated by LoopVerdict::Abort must report FinishReason::Length (step_limit_reached)"
    );
    Ok(())
}

#[tokio::test]
async fn test_l167_c1_interactive_approval_timeout_withdraws_and_cancels()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-l167-c1-approval-ttl")?;
    let test_file_path = temp_dir.path().join(TEST_FILE_NAME);
    std::fs::write(&test_file_path, INITIAL_CONTENT)?;

    flm_chat::turn_tool_dispatch::APPROVAL_TTL_OVERRIDE_MS.store(50, Ordering::SeqCst);

    let backend = Arc::new(MockInferenceBackend::new());
    backend.push_response(vec![
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"edit_file\", \"arguments\": {{\"path\": \"{TEST_FILE_NAME}\", \"old_str\": \"hello\", \"new_str\": \"updated\"}}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ]);

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = temp_dir.path().to_string_lossy().to_string();

    let app = Box::pin(open_test_app(cfg, backend.clone())).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Edit test.txt"))
        .await?;

    let mut approval_requested = false;
    let mut approval_withdrawn = false;
    let mut done_reason = None;

    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ApprovalRequest { .. } => {
                approval_requested = true;
            }
            ChatEvent::ApprovalWithdrawn { .. } => {
                approval_withdrawn = true;
            }
            ChatEvent::Done { reason, .. } => {
                done_reason = Some(reason);
            }
            _ => {}
        }
    }

    flm_chat::turn_tool_dispatch::APPROVAL_TTL_OVERRIDE_MS.store(0, Ordering::SeqCst);

    assert!(approval_requested, "ApprovalRequest must be emitted");
    assert!(
        approval_withdrawn,
        "ApprovalWithdrawn must be emitted when approval TTL elapses"
    );
    assert_eq!(
        done_reason,
        Some(flm_chat::types::FinishReason::Cancelled),
        "Timed-out approval must cancel the turn cleanly"
    );
    assert_eq!(
        std::fs::read_to_string(&test_file_path)?,
        INITIAL_CONTENT,
        "Unapproved edit_file must not mutate the file"
    );
    Ok(())
}

#[tokio::test]
async fn test_l167_c2_two_step_cycle_loop_detection_in_chat() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-l167-c2-two-cycle")?;
    let file_a = temp_dir.path().join("a.txt");
    let file_b = temp_dir.path().join("b.txt");
    std::fs::write(&file_a, "alpha\n")?;
    std::fs::write(&file_b, "beta\n")?;

    let backend = Arc::new(MockInferenceBackend::new());
    let read_a =
        "<tool_call>{\"name\": \"file_read\", \"arguments\": {\"path\": \"a.txt\"}}</tool_call>";
    let read_b =
        "<tool_call>{\"name\": \"file_read\", \"arguments\": {\"path\": \"b.txt\"}}</tool_call>";

    // [A, B, A, B (nudge), A (abort)]
    for call in [read_a, read_b, read_a, read_b, read_a] {
        backend.push_response(vec![
            TokenEvent::Content(call.to_owned()),
            TokenEvent::Finish,
        ]);
    }

    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = temp_dir.path().to_string_lossy().to_string();

    let app = Box::pin(open_test_app(cfg, backend.clone())).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text("Alternate reading a.txt and b.txt"),
        )
        .await?;

    let mut nudge_seen = false;
    let mut done_reason = None;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ToolResult {
                ok: false,
                ref preview,
                ..
            } if preview.contains("<loop_nudge>") && preview.contains("2-step cycle") => {
                nudge_seen = true;
            }
            ChatEvent::Done { reason, .. } => {
                done_reason = Some(reason);
            }
            _ => {}
        }
    }

    assert!(
        nudge_seen,
        "2-step cycle [A, B, A, B] must emit a <loop_nudge> ToolResult on the 4th step"
    );
    assert_eq!(
        done_reason,
        Some(flm_chat::types::FinishReason::Length),
        "Continuing the cycle after nudge must abort with FinishReason::Length"
    );
    assert_eq!(
        backend.recorded_requests().len(),
        5,
        "Turn must terminate on the 5th step without issuing a 6th request"
    );
    Ok(())
}

/// Outcome of one scripted turn: finish reason, previews of successful tool results, and the
/// number of backend requests.
type ScriptedTurn = (Option<flm_chat::types::FinishReason>, Vec<String>, usize);

/// Runs one turn on a fresh app whose mock backend replays `responses` in order.
async fn run_scripted_turn(
    temp_dir: &TempDir,
    responses: Vec<Vec<TokenEvent>>,
    prompt: &str,
) -> Result<ScriptedTurn, Box<dyn Error>> {
    let backend = Arc::new(MockInferenceBackend::new());
    for response in responses {
        backend.push_response(response);
    }
    let mut cfg = ChatConfig::new(temp_dir.path());
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = temp_dir.path().to_string_lossy().to_string();
    let app = Box::pin(open_test_app(cfg, backend.clone())).await?;
    let conv = app.create(PresetId::assistant()).await?;
    let mut stream = app.send(conv, UserInput::text(prompt)).await?;
    let mut done = None;
    let mut executed = Vec::new();
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ToolResult {
                ok: true, preview, ..
            } => executed.push(preview),
            ChatEvent::Done { reason, .. } => done = Some(reason),
            _ => {}
        }
    }
    Ok((done, executed, backend.recorded_requests().len()))
}

/// `prefix` (if any) followed by a sentence the model repeats until the detector trips.
fn degenerate_content(prefix: Option<&str>) -> Vec<TokenEvent> {
    let mut events: Vec<TokenEvent> = prefix
        .map(|text| TokenEvent::Content(text.to_owned()))
        .into_iter()
        .collect();
    events.extend(std::iter::repeat_n(
        TokenEvent::Content("I am repeating the same sentence over and over again. ".to_owned()),
        16,
    ));
    events.push(TokenEvent::Finish);
    events
}

fn final_answer(text: &str) -> Vec<TokenEvent> {
    vec![TokenEvent::Content(text.to_owned()), TokenEvent::Finish]
}

#[tokio::test]
async fn test_l167_c2_streaming_content_and_reasoning_repetition_aborts_turn_without_executing_partial_tools()
-> Result<(), Box<dyn Error>> {
    use flm_chat::types::FinishReason;

    // Case 1: plain degenerate content repetition ends the turn with `Length`.
    let temp_dir = TempDir::new("flm-chat-l167-c2-content-rep")?;
    let (done, executed, requests) = Box::pin(run_scripted_turn(
        &temp_dir,
        vec![degenerate_content(None)],
        "Trigger content repetition",
    ))
    .await?;
    assert_eq!(done, Some(FinishReason::Length));
    assert_eq!(executed.len(), 0);
    assert_eq!(requests, 1, "a degenerate step is not retried");

    // Case 2: a tool call the repetition interrupts is never repaired or executed; Step 0 feeds
    // back `<tool_error>` for bounded recovery, and retry exhaustion ends the turn with `Length`.
    let temp_dir = TempDir::new("flm-chat-l167-c2-partial-call")?;
    let marker_file = temp_dir.path().join("should_not_be_created.txt");
    let partial_write = "<tool_call>{\"name\": \"file_write\", \"arguments\": {\"path\": \"should_not_be_created.txt\", \"content\": \"bad ";
    let (done_recovered, executed_recovered, requests_recovered) = Box::pin(run_scripted_turn(
        &temp_dir,
        vec![
            degenerate_content(Some(partial_write)),
            final_answer("Skipped broken write."),
        ],
        "Write a file",
    ))
    .await?;
    assert_eq!(done_recovered, Some(FinishReason::Stop));
    assert!(
        executed_recovered.is_empty(),
        "an interrupted tool call must not run: {executed_recovered:?}"
    );
    assert!(
        !marker_file.exists(),
        "an interrupted file_write must not create the file"
    );
    assert_eq!(requests_recovered, 2);

    let temp_dir_exhausted = TempDir::new("flm-chat-l167-c2-partial-exhausted")?;
    let marker_exhausted = temp_dir_exhausted.path().join("should_not_be_created.txt");
    let max_attempts = flm_agent::agent_loop::MAX_MALFORMED_TOOL_CALL_RETRIES + 1;
    let exhausted_script: Vec<Vec<TokenEvent>> =
        std::iter::repeat_n(degenerate_content(Some(partial_write)), max_attempts).collect();
    let (done, executed, requests) = Box::pin(run_scripted_turn(
        &temp_dir_exhausted,
        exhausted_script,
        "Write a file",
    ))
    .await?;
    assert_eq!(done, Some(FinishReason::Length));
    assert!(
        executed.is_empty(),
        "an interrupted tool call must not run across retries: {executed:?}"
    );
    assert!(
        !marker_exhausted.exists(),
        "an interrupted file_write must not create the file across retries"
    );
    assert_eq!(requests, max_attempts);

    // Case 3: a tool call completed before the model degenerated still runs, and the turn
    // continues without the degenerate tail.
    let temp_dir = TempDir::new("flm-chat-l167-c2-complete-call")?;
    std::fs::write(temp_dir.path().join(TEST_FILE_NAME), INITIAL_CONTENT)?;
    let read_call = format!(
        "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{TEST_FILE_NAME}\"}}}}</tool_call>\n"
    );
    let (done, executed, requests) = Box::pin(run_scripted_turn(
        &temp_dir,
        vec![
            degenerate_content(Some(&read_call)),
            final_answer("The file says hello."),
        ],
        "Read test.txt",
    ))
    .await?;
    assert_eq!(
        executed.len(),
        1,
        "the completed call runs once: {executed:?}"
    );
    assert!(
        executed
            .iter()
            .all(|preview| preview.contains("bytes_read"))
    );
    assert_eq!(requests, 2, "the turn continues after the tool result");
    assert_eq!(done, Some(FinishReason::Stop));

    // Case 4: degenerate word salad on the reasoning stream ends the turn with `Length`.
    let temp_dir = TempDir::new("flm-chat-l167-c2-reasoning-rep")?;
    let mut reasoning_events: Vec<TokenEvent> = [
        "wait maybe wait ",
        "let wait maybe ",
        "wait wait let ",
        "maybe wait wait ",
        "wait maybe let ",
        "wait wait maybe ",
        "wait let wait ",
        "maybe wait wait ",
        "let wait maybe ",
        "wait wait wait ",
        "maybe wait let ",
        "wait wait maybe ",
    ]
    .into_iter()
    .map(|chunk| TokenEvent::Reasoning(chunk.to_owned()))
    .collect();
    reasoning_events.push(TokenEvent::Finish);
    let (done, executed, _) = Box::pin(run_scripted_turn(
        &temp_dir,
        vec![reasoning_events],
        "Trigger reasoning word-salad repetition",
    ))
    .await?;
    assert_eq!(done, Some(FinishReason::Length));
    assert_eq!(executed.len(), 0);
    Ok(())
}
