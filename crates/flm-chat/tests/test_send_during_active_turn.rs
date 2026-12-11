// verification-level: V5
//! Integration tests for `L171.D.1`:
//! 1. Calling `ChatApp::send` on a conversation while a turn is already active never cancels
//!    or clobbers the in-flight generation; the follow-up turn serializes behind the active turn
//!    and appends onto the reloaded `ConversationTree`.
//! 2. `ChatApp::stop_active_turn_for_conversation` only cancels the turn belonging to the
//!    target conversation while leaving concurrent turns in other conversations untouched,
//!    and preserves partial assistant output as `TurnExecutionStatus::StoppedByUser`.
//! 3. `ChatApp::shutdown` commits any remaining `DurableGenerationCheckpoint` partial assistant
//!    text into `ConversationTree` as `TurnExecutionStatus::StoppedByUser`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    error::Error,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Role, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, DurableGenerationCheckpoint, FinishReason,
    ModelStatus, PresetId, TurnExecutionStatus, UserInput, events::ChatEvent, types::TurnId,
};
use tokio::sync::Notify;

const PROMPT_1: &str = "USER_PROMPT_ONE";
const PROMPT_2: &str = "USER_PROMPT_TWO";
const TURN_1_PART_A: &str = "FIRST_TURN_ALPHA ";
const TURN_1_PART_B: &str = "FIRST_TURN_OMEGA";
const TURN_2_REPLY: &str = "SECOND_TURN_COMPLETE_REPLY";
const CONV_A_PARTIAL: &str = "CONV_A_PARTIAL_BEFORE_STOP";
const CONV_B_PART_1: &str = "CONV_B_STREAM_1 ";
const CONV_B_PART_2: &str = "CONV_B_STREAM_2";
const SHUTDOWN_PARTIAL: &str = "PARTIAL_ASSISTANT_TEXT_SAVED_ON_SHUTDOWN";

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
        if let Err(err) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed to remove temp dir in test teardown: {err}"
            );
        }
    }
}

struct GatedStep {
    initial_events: VecDeque<TokenEvent>,
    first_emitted: Arc<Notify>,
    release_gate: Option<Arc<Notify>>,
    trailing_events: VecDeque<TokenEvent>,
}

#[derive(Clone)]
struct GatedStreamBackend {
    caps: BackendCaps,
    steps: Arc<Mutex<VecDeque<GatedStep>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl std::fmt::Debug for GatedStreamBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GatedStreamBackend").finish_non_exhaustive()
    }
}

impl GatedStreamBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(16384),
                execution_path: ExecutionPath::Mock,
            },
            steps: Arc::new(Mutex::new(VecDeque::new())),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_gated_step(
        &self,
        initial: Vec<TokenEvent>,
        trailing: Vec<TokenEvent>,
    ) -> (Arc<Notify>, Arc<Notify>) {
        let first_emitted = Arc::new(Notify::new());
        let release_gate = Arc::new(Notify::new());
        {
            let mut guard = match self.steps.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.push_back(GatedStep {
                initial_events: initial.into(),
                first_emitted: Arc::clone(&first_emitted),
                release_gate: Some(Arc::clone(&release_gate)),
                trailing_events: trailing.into(),
            });
        }
        (first_emitted, release_gate)
    }

    fn push_immediate_step(&self, events: Vec<TokenEvent>) {
        let mut guard = match self.steps.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push_back(GatedStep {
            initial_events: events.into(),
            first_emitted: Arc::new(Notify::new()),
            release_gate: None,
            trailing_events: VecDeque::new(),
        });
    }

    fn recorded_requests(&self) -> Vec<GenerateRequest> {
        let guard = match self.recorded_requests.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }
}

struct GatedGenerationHandle {
    step: GatedStep,
    gate_released: bool,
    aborted: Arc<AtomicBool>,
}

impl std::fmt::Debug for GatedGenerationHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GatedGenerationHandle")
            .field("gate_released", &self.gate_released)
            .finish_non_exhaustive()
    }
}

impl GenerationHandle for GatedGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            if let Some(ev) = self.step.initial_events.pop_front() {
                if self.step.initial_events.is_empty() {
                    self.step.first_emitted.notify_one();
                }
                return Some(ev);
            }
            if !self.gate_released {
                self.gate_released = true;
                if let Some(ref gate) = self.step.release_gate {
                    gate.notified().await;
                }
            }
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            self.step.trailing_events.pop_front()
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::SeqCst);
        if let Some(ref gate) = self.step.release_gate {
            gate.notify_one();
        }
    }
}

impl InferenceBackend for GatedStreamBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        {
            let mut rec = match self.recorded_requests.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            rec.push(req);
        }
        let step = {
            let mut guard = match self.steps.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.pop_front().unwrap_or_else(|| GatedStep {
                initial_events: VecDeque::from([
                    TokenEvent::Content("default".to_owned()),
                    TokenEvent::Finish,
                ]),
                first_emitted: Arc::new(Notify::new()),
                release_gate: None,
                trailing_events: VecDeque::new(),
            })
        };
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(GatedGenerationHandle {
                step,
                gate_released: false,
                aborted: Arc::new(AtomicBool::new(false)),
            });
            Ok(handle)
        })
    }
}

async fn setup_app(dir: &TempDir) -> Result<(ChatApp, Arc<GatedStreamBackend>), Box<dyn Error>> {
    let backend = Arc::new(GatedStreamBackend::new());
    let mut cfg = ChatConfig::new(dir.path().to_path_buf());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend.clone()).await?;
    app.catalogue()
        .write()
        .await
        .set_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None);
    Ok((app, backend))
}

async fn collect_stream_text_and_reason(
    mut stream: flm_chat::TurnStream,
) -> (String, Option<FinishReason>) {
    let mut text = String::new();
    let mut reason = None;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text: chunk } | ChatEvent::AssistantDelta { text: chunk, .. } => {
                text.push_str(&chunk);
            }
            ChatEvent::Done { reason: r, .. } => {
                reason = Some(r);
                break;
            }
            ChatEvent::Error(_) => break,
            _ => {}
        }
    }
    (text, reason)
}

#[tokio::test]
async fn send_during_active_turn_serializes_and_preserves_both_turns() -> Result<(), Box<dyn Error>>
{
    let dir = TempDir::new("flm-l171-d1-serialize")?;
    let (app, backend) = setup_app(&dir).await?;
    let conv = app.create(PresetId::assistant()).await?;

    let (turn1_emitted, turn1_release) = backend.push_gated_step(
        vec![TokenEvent::Content(TURN_1_PART_A.to_owned())],
        vec![
            TokenEvent::Content(TURN_1_PART_B.to_owned()),
            TokenEvent::Finish,
        ],
    );
    backend.push_immediate_step(vec![
        TokenEvent::Content(TURN_2_REPLY.to_owned()),
        TokenEvent::Finish,
    ]);

    let stream1 = app.send(conv.clone(), UserInput::text(PROMPT_1)).await?;
    turn1_emitted.notified().await;

    assert!(
        app.is_conversation_streaming(&conv).await,
        "conversation must report streaming while Turn 1 is in flight"
    );
    assert!(
        !app.active_turn_ids().await.is_empty(),
        "active_turn_ids must be non-empty while Turn 1 is in flight"
    );

    // Call send on the same conversation while Turn 1 is still streaming!
    let stream2 = app.send(conv.clone(), UserInput::text(PROMPT_2)).await?;

    // Turn 1 must still be active and not cancelled.
    assert!(
        app.is_conversation_streaming(&conv).await,
        "sending a follow-up turn must never cancel the in-flight turn"
    );

    // Release Turn 1 and collect both streams.
    turn1_release.notify_one();
    let (text1, reason1) = collect_stream_text_and_reason(stream1).await;
    assert_eq!(reason1, Some(FinishReason::Stop));
    assert_eq!(text1, format!("{TURN_1_PART_A}{TURN_1_PART_B}"));

    let (text2, reason2) = collect_stream_text_and_reason(stream2).await;
    assert_eq!(reason2, Some(FinishReason::Stop));
    assert_eq!(text2, TURN_2_REPLY);

    // Verify the 2nd backend request included Turn 1's user & assistant messages.
    let reqs = backend.recorded_requests();
    assert_eq!(reqs.len(), 2);
    let second_req_texts: Vec<(Role, String)> = reqs[1]
        .messages
        .iter()
        .filter(|m| m.role != Role::System)
        .map(|m| {
            let body = m
                .content
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("");
            (m.role, body)
        })
        .collect();
    assert_eq!(
        second_req_texts,
        vec![
            (Role::User, PROMPT_1.to_owned()),
            (Role::Assistant, format!("{TURN_1_PART_A}{TURN_1_PART_B}")),
            (Role::User, PROMPT_2.to_owned()),
        ]
    );

    // Verify persisted ConversationTree has all 4 messages intact.
    let tree = app.get_conversation(&conv).await?;
    let active_msgs = tree.active_messages();
    assert_eq!(active_msgs.len(), 4);
    assert_eq!(active_msgs[1].role, Role::Assistant);
    assert_eq!(active_msgs[3].role, Role::Assistant);

    app.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn stop_active_turn_for_conversation_isolates_target_and_preserves_partial_text()
-> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("flm-l171-d1-scoped-stop")?;
    let (app, backend) = setup_app(&dir).await?;
    let conv_a = app.create(PresetId::assistant()).await?;
    let conv_b = app.create(PresetId::assistant()).await?;

    let (a_emitted, _a_release) = backend.push_gated_step(
        vec![TokenEvent::Content(CONV_A_PARTIAL.to_owned())],
        vec![
            TokenEvent::Content("NEVER_EMITTED".to_owned()),
            TokenEvent::Finish,
        ],
    );
    let (b_emitted, b_release) = backend.push_gated_step(
        vec![TokenEvent::Content(CONV_B_PART_1.to_owned())],
        vec![
            TokenEvent::Content(CONV_B_PART_2.to_owned()),
            TokenEvent::Finish,
        ],
    );

    let stream_a = app
        .send(conv_a.clone(), UserInput::text("Prompt A"))
        .await?;
    a_emitted.notified().await;

    let stream_b = app
        .send(conv_b.clone(), UserInput::text("Prompt B"))
        .await?;
    b_emitted.notified().await;

    // Stop ONLY conv_a while conv_b is also streaming.
    app.stop_active_turn_for_conversation(Some(&conv_a)).await?;

    let (text_a, reason_a) = collect_stream_text_and_reason(stream_a).await;
    assert_eq!(reason_a, Some(FinishReason::Cancelled));
    assert_eq!(text_a, CONV_A_PARTIAL);

    // conv_b must still be active and complete normally once released.
    assert!(app.is_conversation_streaming(&conv_b).await);
    b_release.notify_one();
    let (text_b, reason_b) = collect_stream_text_and_reason(stream_b).await;
    assert_eq!(reason_b, Some(FinishReason::Stop));
    assert_eq!(text_b, format!("{CONV_B_PART_1}{CONV_B_PART_2}"));

    // Verify conv_a persisted partial text with StoppedByUser status.
    let tree_a = app.get_conversation(&conv_a).await?;
    let cursor_a = tree_a.cursor.as_ref().ok_or("conv_a cursor missing")?;
    let node_a = tree_a.nodes.get(cursor_a).ok_or("conv_a node missing")?;
    assert_eq!(node_a.content_text(), CONV_A_PARTIAL);
    assert_eq!(
        node_a.execution_status,
        Some(TurnExecutionStatus::StoppedByUser)
    );

    app.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn shutdown_commits_checkpoint_partial_text_to_conversation_tree()
-> Result<(), Box<dyn Error>> {
    let dir = TempDir::new("flm-l171-d1-shutdown-cp")?;
    let (app, _backend) = setup_app(&dir).await?;
    let conv = app.create(PresetId::assistant()).await?;

    let mut tree = app.get_conversation(&conv).await?;
    tree.append_user_message("User before shutdown".to_owned(), Vec::new())?;
    let asst_id = tree.append_assistant_placeholder(Some(DEFAULT_MODEL_NAME.to_owned()))?;
    app.save_conversation(&conv, tree).await?;

    let turn_id = TurnId::new("turn_shutdown_cp_01");
    let cp = DurableGenerationCheckpoint {
        run_id: "run_shutdown_cp_01".to_owned(),
        trajectory_id: conv.as_str().to_owned(),
        turn_index: 0,
        model_id: DEFAULT_MODEL_NAME.to_owned(),
        committed_token_count: 7,
        partial_assistant_text: SHUTDOWN_PARTIAL.to_owned(),
        partial_thinking_text: String::new(),
        radix_kv_snapshot_id: String::new(),
        rng_seed_state: 42,
        partial_token_ids: vec![1, 2, 3, 4, 5, 6, 7],
        checkpointed_at_ms: 1_700_000_000_000,
    };
    app.put_checkpoint(turn_id.as_str(), &cp).await?;

    let mut session = app
        .get_session_state()
        .await?
        .unwrap_or_else(flm_chat::SessionState::default);
    session.upsert_in_flight(flm_chat::InFlightTurnRef::new(
        conv.clone(),
        turn_id.clone(),
        1_700_000_000,
    ));
    app.put_session_state(&session).await?;

    app.shutdown().await?;

    let reloaded = app.get_conversation(&conv).await?;
    let asst_node = reloaded
        .nodes
        .get(&asst_id)
        .ok_or("assistant node missing after shutdown")?;
    assert_eq!(asst_node.content_text(), SHUTDOWN_PARTIAL);
    assert_eq!(
        asst_node.execution_status,
        Some(TurnExecutionStatus::StoppedByUser)
    );
    assert!(app.get_checkpoint(turn_id.as_str()).await?.is_none());
    Ok(())
}
