// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L83.D.3`: Reactive Turn Wakeup When Background `PendingAsync` Tools
//! or Subagents Complete After Turn End (`crates/flm-chat/src/turn_exec.rs`, `crates/flm-chat/src/app_queue.rs`).
//!
//! Verifies that a background tool (`PendingAsync` / `AsyncToolCompleted`) that finishes `500ms`
//! after Turn 1 ends automatically triggers Turn 2 (`QueuedMessageItem::next_turn`) and commits
//! the completed tool payload and Turn 2 response into `state.tree`.
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, durable::AsyncTaskId,
    inbox::AgentInboxMessage,
};
use flm_chat::{ChatApp, ChatConfig, UserInput, types::PresetId};
use tempfile::tempdir;

const COMPLETED_BG_MARKER: &str = "ASYNC_TOOL_FINISHED_OK_42_PASSED";

#[derive(Debug)]
struct ReactiveMockHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for ReactiveMockHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct ReactiveWakeupBackend {
    caps: BackendCaps,
    turn_count: AtomicUsize,
}

impl ReactiveWakeupBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            turn_count: AtomicUsize::new(0),
        }
    }
}

impl InferenceBackend for ReactiveWakeupBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let idx = self.turn_count.fetch_add(1, Ordering::SeqCst);
        let reply = if idx == 0 {
            "Turn 1 complete; background task_bg_1 is still running in PendingAsync.".to_owned()
        } else {
            "Turn 2 reactive wakeup processed ASYNC_TOOL_FINISHED_OK_42_PASSED.".to_owned()
        };
        let events = vec![TokenEvent::Content(reply), TokenEvent::Finish];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(ReactiveMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_pending_async_tool_finishing_500ms_after_turn_1_triggers_reactive_turn_2() {
    let dir = tempdir().expect("tempdir");
    let backend = Arc::new(ReactiveWakeupBackend::new());
    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend.clone())
        .await
        .expect("open ChatApp");

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");
    app.catalogue().write().await.set_status(
        flm_chat::DEFAULT_MODEL_NAME,
        flm_chat::ModelStatus::Ready,
        None,
    );

    // Run Turn 1 to completion
    let mut stream1 = app
        .send(
            conv_id.clone(),
            UserInput::text("Start long background test suite"),
        )
        .await
        .expect("send turn 1");
    while stream1.next().await.is_some() {}
    assert_eq!(backend.turn_count.load(Ordering::SeqCst), 1);

    // 500ms after Turn 1 ends, the promoted PendingAsync task finishes and delivers AsyncToolCompleted to AgentInbox
    tokio::time::sleep(Duration::from_millis(500)).await;
    let _msg_id = app.inbox().deliver(
        conv_id.as_str(),
        AgentInboxMessage::AsyncToolCompleted {
            task_id: AsyncTaskId::from_seq(1),
            tool_name: "cargo_test_bg".to_owned(),
            duration_ms: 3_000,
            is_error: false,
            output_text: COMPLETED_BG_MARKER.to_owned(),
        },
        1_000,
    );

    // Wait for the reactive inbox wakeup watcher to automatically run Turn 2
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while backend.turn_count.load(Ordering::SeqCst) < 2 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    assert!(
        backend.turn_count.load(Ordering::SeqCst) >= 2,
        "L83.D.3: AsyncToolCompleted arriving 500ms after Turn 1 must automatically trigger Turn 2"
    );

    // Verify completed background payload and Turn 2 assistant response are recorded in state.tree
    let mut all_text = String::new();
    for _retry in 0..20_usize {
        all_text.clear();
        let tree = app.get_conversation(&conv_id).await.expect("load tree");
        for msg in tree.active_messages() {
            for part in msg.content {
                if let ContentPart::Text(t) = part {
                    all_text.push_str(&t);
                    all_text.push('\n');
                }
            }
        }
        if all_text.contains(COMPLETED_BG_MARKER)
            && all_text.contains("Turn 2 reactive wakeup processed")
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    assert!(
        all_text.contains(COMPLETED_BG_MARKER),
        "state.tree must contain completed background tool payload {COMPLETED_BG_MARKER}, got:\n{all_text}"
    );
    assert!(
        all_text.contains("Turn 2 reactive wakeup processed"),
        "state.tree must contain Turn 2 assistant response, got:\n{all_text}"
    );
}
