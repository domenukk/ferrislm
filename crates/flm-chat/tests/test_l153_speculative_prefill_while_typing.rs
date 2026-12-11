// verification-level: V5
//! Acceptance test for Speculative Prefill While Typing in Composer (`Track L153.H.4`).
//!
//! Asserts that:
//! 1. When the composer is focused on a conversation with history, background speculative prefill
//!    triggers on the stable history prefix.
//! 2. The background task prefills tokens into the cache without blocking the UI thread.
//! 3. Editing a previous message or unfocusing cancels the active speculative prefill task.
//! 4. Gate R: when `GATE_R_DISABLE_SPECULATIVE_PREFILL` is set, speculative prefill is suppressed
//!    and returns false with 0 prefilled tokens.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    error::Error,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, GATE_R_DISABLE_SPECULATIVE_PREFILL, ModelStatus,
    PresetId, UserInput,
};
use tempfile::TempDir;

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Debug)]
struct MockSpeculativeHandle {
    events: Vec<TokenEvent>,
    idx: usize,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for MockSpeculativeHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::Acquire) {
                return None;
            }
            // Small simulated delay for async background processing
            tokio::time::sleep(Duration::from_millis(5)).await;
            if self.idx < self.events.len() {
                let ev = self.events[self.idx].clone();
                self.idx = self.idx.saturating_add(1);
                Some(ev)
            } else {
                None
            }
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::Release);
    }
}

#[derive(Debug)]
struct MockSpeculativeBackend {
    caps: BackendCaps,
    submission_count: std::sync::atomic::AtomicUsize,
    recorded_requests: std::sync::Mutex<Vec<GenerateRequest>>,
}

impl MockSpeculativeBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            submission_count: std::sync::atomic::AtomicUsize::new(0),
            recorded_requests: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn submissions(&self) -> usize {
        self.submission_count.load(Ordering::Acquire)
    }
}

impl InferenceBackend for MockSpeculativeBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.submission_count.fetch_add(1, Ordering::Release);
        let rec = &self.recorded_requests;
        rec.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(req.clone());

        Box::pin(async move {
            let events = if req.max_tokens == Some(TokenCount::new(0)) {
                // Prefill-only request from speculative background worker
                vec![TokenEvent::Finish]
            } else {
                // Normal generation request
                vec![
                    TokenEvent::Content("Hello from mock assistant".to_owned()),
                    TokenEvent::Finish,
                ]
            };

            let handle: Box<dyn GenerationHandle> = Box::new(MockSpeculativeHandle {
                events,
                idx: 0,
                aborted: Arc::new(AtomicBool::new(false)),
            });
            Ok(handle)
        })
    }
}

async fn create_test_app(
    backend: Arc<MockSpeculativeBackend>,
) -> Result<(ChatApp, TempDir), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let mut cfg = ChatConfig::new(tmp.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok((app, tmp))
}

#[tokio::test]
async fn test_speculative_prefill_while_composer_focused_warms_history()
-> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    GATE_R_DISABLE_SPECULATIVE_PREFILL.store(false, Ordering::SeqCst);
    let backend = Arc::new(MockSpeculativeBackend::new());
    let (app, _tmp) = create_test_app(Arc::clone(&backend)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    // Turn 1: Normal conversation turn
    let input1 = UserInput::text("Explain time to first token optimization in detail");
    let mut stream1 = app.send(conv_id.clone(), input1).await?;
    while let Some(event) = stream1.next().await {
        if matches!(event, flm_chat::events::ChatEvent::Done { .. }) {
            break;
        }
    }
    assert_eq!(backend.submissions(), 1, "Turn 1 must submit 1 request");

    // 2. User focuses composer for Turn 2: triggers speculative background prefill
    let triggered = app.start_speculative_prefill(&conv_id).await?;
    assert!(
        triggered,
        "Speculative prefill must trigger for conversation with history"
    );

    // Allow background prefill task to run
    tokio::time::sleep(Duration::from_millis(50)).await;

    assert_eq!(
        backend.submissions(),
        2,
        "Speculative prefill must submit prefill-only request to backend"
    );

    // 3. User submits turn: receipt indicates tokens were prefilled in the background
    let receipt = app
        .inner()
        .speculative_prefill
        .on_turn_submitted(&conv_id)
        .expect("Receipt must exist after speculative prefill completed");
    assert!(
        receipt.prefilled_tokens > 0,
        "Receipt must report prefilled tokens"
    );
    assert!(receipt.completed, "Receipt must mark prefill completed");

    Ok(())
}

#[tokio::test]
async fn test_speculative_prefill_cancelled_on_edit() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    GATE_R_DISABLE_SPECULATIVE_PREFILL.store(false, Ordering::SeqCst);
    let backend = Arc::new(MockSpeculativeBackend::new());
    let (app, _tmp) = create_test_app(Arc::clone(&backend)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    // Turn 1
    let input1 = UserInput::text("First question");
    let mut stream1 = app.send(conv_id.clone(), input1).await?;
    while let Some(event) = stream1.next().await {
        if matches!(event, flm_chat::events::ChatEvent::Done { .. }) {
            break;
        }
    }

    // User starts typing (composer focus)
    let triggered = app.start_speculative_prefill(&conv_id).await?;
    assert!(triggered, "Speculative prefill must start");

    // User edits earlier message or navigates away -> cancel speculative task
    let cancelled = app.cancel_speculative_prefill(&conv_id);
    assert!(
        cancelled,
        "Cancel must return true for active speculative task"
    );

    let is_active = app.inner().speculative_prefill.is_active(&conv_id);
    assert!(
        !is_active,
        "Task must no longer be active after cancellation"
    );

    Ok(())
}

#[tokio::test]
async fn test_gate_r_disabling_speculative_prefill_suppresses_prefill() -> Result<(), Box<dyn Error>>
{
    let _lock = TEST_MUTEX.lock().await;
    // 1. Enable Gate R perturbation
    GATE_R_DISABLE_SPECULATIVE_PREFILL.store(true, Ordering::SeqCst);
    let backend = Arc::new(MockSpeculativeBackend::new());
    let (app, _tmp) = create_test_app(Arc::clone(&backend)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    // Turn 1
    let input1 = UserInput::text("Question before Gate R test");
    let mut stream1 = app.send(conv_id.clone(), input1).await?;
    while let Some(event) = stream1.next().await {
        if matches!(event, flm_chat::events::ChatEvent::Done { .. }) {
            break;
        }
    }
    assert_eq!(backend.submissions(), 1);

    // Composer focused while Gate R is active -> must be suppressed
    let triggered = app.start_speculative_prefill(&conv_id).await?;
    assert!(
        !triggered,
        "Gate R perturbation: speculative prefill must be suppressed when flag is set"
    );

    assert_eq!(
        backend.submissions(),
        1,
        "Gate R perturbation: backend must receive 0 additional prefill submissions"
    );

    // Reset flag immediately
    GATE_R_DISABLE_SPECULATIVE_PREFILL.store(false, Ordering::SeqCst);
    Ok(())
}

#[tokio::test]
async fn test_composer_focus_typing_and_send_message_consumes_speculative_prefill()
-> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    GATE_R_DISABLE_SPECULATIVE_PREFILL.store(false, Ordering::SeqCst);
    let backend = Arc::new(MockSpeculativeBackend::new());
    let (app, _tmp) = create_test_app(Arc::clone(&backend)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    // Turn 1
    let mut stream1 = app
        .send(conv_id.clone(), UserInput::text("Initial turn context"))
        .await?;
    while let Some(event) = stream1.next().await {
        if matches!(event, flm_chat::events::ChatEvent::Done { .. }) {
            break;
        }
    }
    assert_eq!(backend.submissions(), 1);

    // Focus composer -> triggers background speculative prefill
    let focused_triggered = app.on_composer_focused(&conv_id).await?;
    assert!(focused_triggered, "on_composer_focused must start prefill");

    // Typing non-empty draft keeps speculative prefill active
    let draft_active = app
        .update_composer_draft_with_prefill(&conv_id, "Follow-up question while typing")
        .await?;
    assert!(
        draft_active,
        "update_composer_draft_with_prefill must keep prefill active"
    );

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        backend.submissions(),
        2,
        "Background speculative prefill must have submitted 1 prefill request"
    );

    // Submitting message via send_message consumes the speculative prefill receipt
    let (mut stream2, receipt_opt) = app
        .send_message(&conv_id, UserInput::text("Follow-up question while typing"))
        .await?;
    let receipt = receipt_opt.expect("send_message must return SpeculativePrefillReceipt");
    assert!(receipt.prefilled_tokens > 0);
    assert!(receipt.completed);

    while let Some(event) = stream2.next().await {
        if matches!(event, flm_chat::events::ChatEvent::Done { .. }) {
            break;
        }
    }

    // Clearing composer draft cancels any active speculative prefill
    let _started = app.on_composer_focused(&conv_id).await?;
    let after_clear = app.update_composer_draft_with_prefill(&conv_id, "").await?;
    assert!(
        !after_clear,
        "Clearing composer draft must cancel speculative prefill"
    );

    Ok(())
}

#[tokio::test]
async fn test_speculative_prefill_on_new_empty_conversation_warms_system_prompt()
-> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    GATE_R_DISABLE_SPECULATIVE_PREFILL.store(false, Ordering::SeqCst);
    let backend = Arc::new(MockSpeculativeBackend::new());
    let (app, _tmp) = create_test_app(Arc::clone(&backend)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    let triggered = app.start_speculative_prefill(&conv_id).await?;
    assert!(
        triggered,
        "Speculative prefill must trigger for fresh conversation to warm system prompt"
    );

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        backend.submissions(),
        1,
        "Speculative prefill must submit 1 prefill-only request for system prompt"
    );

    let (req_len, max_tokens, first_role) = {
        let recorded = backend
            .recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let first = recorded.first().cloned();
        (
            recorded.len(),
            first.as_ref().and_then(|r| r.max_tokens),
            first
                .as_ref()
                .and_then(|r| r.messages.first().map(|m| m.role)),
        )
    };
    assert_eq!(req_len, 1);
    assert_eq!(max_tokens, Some(TokenCount::new(0)));
    assert_eq!(first_role, Some(flm_agent::Role::System));

    Ok(())
}
