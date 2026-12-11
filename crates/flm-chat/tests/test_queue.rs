// verification-level: V5
//! Integration tests for dual-mode message queue and turn stop preservation.
#![cfg(test)]

use std::{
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
    ChatApp, ChatConfig, ConversationId, DEFAULT_MODEL_NAME, FinishReason, ModelStatus,
    QueueItemKind, QueueState, QueuedMessageItem, TurnExecutionStatus, TurnQueueController,
    UserInput,
};

#[derive(Debug, Clone)]
struct SlowTestBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
    event_delay_ms: u64,
}

impl SlowTestBackend {
    fn new(event_delay_ms: u64) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(Vec::new())),
            event_delay_ms,
        }
    }

    fn push_response(&self, events: Vec<TokenEvent>) {
        match self.responses.lock() {
            Ok(mut guard) => guard.push(events),
            Err(poisoned) => {
                let mut guard = poisoned.into_inner();
                guard.push(events);
            }
        }
    }
}

#[derive(Debug)]
struct SlowHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
    delay_ms: u64,
}

impl GenerationHandle for SlowHandle {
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

impl InferenceBackend for SlowTestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let events = match self.responses.lock() {
            Ok(mut guard) => {
                if guard.is_empty() {
                    vec![
                        TokenEvent::Content("Hello from mock ".to_owned()),
                        TokenEvent::Content("slow turn output".to_owned()),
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
        };

        let handle: Box<dyn GenerationHandle> = Box::new(SlowHandle {
            events: events.into_iter(),
            aborted: Arc::new(AtomicBool::new(false)),
            delay_ms: self.event_delay_ms,
        });

        Box::pin(async move { Ok(handle) })
    }
}

#[test]
fn test_queue_item_kind_and_state_properties() {
    let next = QueueItemKind::NextTurn;
    assert!(next.is_next_turn());
    assert!(!next.is_task_step());
    assert_eq!(next.step_info(), None);
    assert_eq!(next.to_string(), "next_turn");

    let step = QueueItemKind::TaskStep {
        step_index: 2,
        total_steps: 5,
    };
    assert!(!step.is_next_turn());
    assert!(step.is_task_step());
    assert_eq!(step.step_info(), Some((2, 5)));
    assert_eq!(step.to_string(), "task_step(2/5)");

    let state_active = QueueState::Active;
    assert!(state_active.is_active());
    assert!(!state_active.is_paused());
    assert_eq!(state_active.as_str(), "active");

    let state_appr = QueueState::PausedForApproval;
    assert!(!state_appr.is_active());
    assert!(state_appr.is_paused());
    assert!(state_appr.is_paused_for_approval());
    assert_eq!(state_appr.as_str(), "paused_for_approval");

    let state_err = QueueState::PausedOnError;
    assert!(!state_err.is_active());
    assert!(state_err.is_paused());
    assert!(state_err.is_paused_on_error());
    assert_eq!(state_err.as_str(), "paused_on_error");
}

#[test]
fn test_turn_queue_controller_crud_and_reorder() {
    let conv_id = ConversationId::new("conv_test_123");
    let mut queue = TurnQueueController::new(conv_id);
    assert!(queue.is_empty());
    assert_eq!(queue.len(), 0);

    let item1 = QueuedMessageItem::next_turn("Item 1", Vec::new());
    let id1 = item1.queue_id.clone();
    let item2 = QueuedMessageItem::task_step("Item 2", 1, 3, Vec::new());
    let id2 = item2.queue_id.clone();
    let item3 = QueuedMessageItem::task_step("Item 3", 2, 3, Vec::new());

    assert_eq!(queue.enqueue(item1), 1);
    assert_eq!(queue.enqueue(item2), 2);
    assert_eq!(queue.enqueue(item3), 3);
    assert_eq!(queue.len(), 3);
    assert!(!queue.is_empty());

    assert_eq!(
        queue.peek_next().map(|i| i.queue_id.as_str()),
        Some(id1.as_str())
    );

    // Edit item
    assert!(queue.edit_item(&id2, "Item 2 Edited".to_owned(), vec!["att1".to_owned()]));
    assert_eq!(
        queue.items.get(1).map(|i| i.prompt_text.as_str()),
        Some("Item 2 Edited")
    );
    assert_eq!(
        queue.items.get(1).map(|i| i.attachment_ids.as_slice()),
        Some(&["att1".to_owned()][..])
    );

    // Reorder items
    assert!(queue.reorder(0, 2));
    assert_eq!(
        queue.items.get(2).map(|i| i.queue_id.as_str()),
        Some(id1.as_str())
    );

    // Pause state prevents dequeue
    queue.pause_for_approval();
    assert!(queue.state.is_paused_for_approval());
    assert!(queue.dequeue_next().is_none());

    queue.resume();
    assert!(queue.state.is_active());
    let popped = queue.dequeue_next();
    assert!(popped.is_some());
    assert_eq!(queue.len(), 2);

    // Remove item
    let removed = queue.remove(&id1);
    assert!(removed.is_some());
    assert_eq!(queue.len(), 1);

    // Clear
    queue.clear();
    assert!(queue.is_empty());
}

const MAX_STOP_RESPONSE_DURATION: Duration = Duration::from_secs(1);
const STREAM_EVENT_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

async fn consume_stream_and_stop(
    app: &ChatApp,
    stream: &mut flm_chat::TurnStream,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut turn_id_opt = None;
    let mut received_tokens: u32 = 0;
    let start_t = std::time::Instant::now();
    while let Some(event) = stream.next().await {
        match event {
            flm_chat::ChatEvent::TurnStarted { turn, .. } => {
                turn_id_opt = Some(turn);
            }
            flm_chat::ChatEvent::Delta { .. } => {
                received_tokens = received_tokens.saturating_add(1);
                if received_tokens >= 1
                    && let Some(t_id) = turn_id_opt.take()
                {
                    let stop_t0 = std::time::Instant::now();
                    app.stop(t_id).await?;
                    let stop_duration = stop_t0.elapsed();
                    assert!(
                        stop_duration < MAX_STOP_RESPONSE_DURATION,
                        "stop took too long: {stop_duration:?}"
                    );
                }
            }
            flm_chat::ChatEvent::Done { reason, .. } => {
                assert_eq!(reason, FinishReason::Cancelled);
                break;
            }
            _ => {}
        }
        assert!(
            start_t.elapsed() <= STREAM_EVENT_WAIT_TIMEOUT,
            "Test timed out waiting for turn events"
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_chat_app_queue_and_stop_invariants() -> Result<(), Box<dyn std::error::Error>> {
    let tmp_dir = tempfile::tempdir()?;
    let config = ChatConfig::new(tmp_dir.path());
    let backend = Arc::new(SlowTestBackend::new(30));
    backend.push_response(vec![
        TokenEvent::Content("Token 1 ".to_owned()),
        TokenEvent::Content("Token 2 ".to_owned()),
        TokenEvent::Content("Token 3 ".to_owned()),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Content("Interrupted response completed".to_owned()),
        TokenEvent::Finish,
    ]);

    let backend_trait: Arc<dyn InferenceBackend> = backend.clone();
    let app = ChatApp::open(config, backend_trait).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv = app.create(flm_chat::PresetId::assistant()).await?;

    // Queue messages via ChatApp API
    let item1 = QueuedMessageItem::next_turn("Queued follow-up", Vec::new());
    let q_id = item1.queue_id.clone();
    let depth = app.queue_message(conv.clone(), item1).await?;
    assert_eq!(depth, 1);

    let queue_snapshot = app.get_queue(&conv).await;
    assert_eq!(queue_snapshot.len(), 1);
    assert_eq!(
        queue_snapshot.items.first().map(|i| i.queue_id.as_str()),
        Some(q_id.as_str())
    );

    // Pause and resume queue
    app.pause_queue(&conv, false).await;
    let paused_q = app.get_queue(&conv).await;
    assert!(paused_q.state.is_paused_for_approval());

    app.resume_queue(&conv).await;
    let resumed_q = app.get_queue(&conv).await;
    assert!(resumed_q.state.is_active());

    // Start a streaming turn and test immediate Stop (< 50ms) + partial preservation
    let mut stream = app
        .send(conv.clone(), UserInput::text("Run slow generation"))
        .await?;

    consume_stream_and_stop(&app, &mut stream).await?;

    // Check conversation tree in store: partial output preserved, execution_status is StoppedByUser
    let tree = app.get_conversation(&conv).await?;
    let Some(cursor_id) = tree.cursor else {
        return Err("cursor missing".into());
    };
    let Some(node) = tree.nodes.get(&cursor_id) else {
        return Err("cursor node missing".into());
    };
    assert_eq!(
        node.execution_status,
        Some(TurnExecutionStatus::StoppedByUser)
    );
    assert!(
        !node.content_text().is_empty(),
        "partial output must be preserved"
    );

    // Interrupt and send now
    let mut int_stream = app
        .interrupt_and_send_now(conv.clone(), &q_id, None)
        .await?;
    let mut int_done = false;
    while let Some(ev) = int_stream.next().await {
        if let flm_chat::ChatEvent::Done { reason, .. } = ev {
            assert_eq!(reason, FinishReason::Stop);
            int_done = true;
            break;
        }
    }
    assert!(int_done, "interrupted stream completed");
    let final_queue = app.get_queue(&conv).await;
    assert!(final_queue.is_empty(), "interrupted item was dequeued");
    Ok(())
}
