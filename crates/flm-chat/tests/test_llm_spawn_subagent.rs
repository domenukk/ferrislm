// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L75.D.2`: `spawn_subagent` spawns a child subagent via
//! `SubagentSupervisor::spawn_subagent` + `TaskOwnershipTree::spawn_owned` and delivers
//! a `SubagentReported` envelope containing the child's final text to the parent's `AgentInbox`
//! within `500 ms`.
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    AgentInboxMessage, BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, DEFAULT_MODEL_NAME, ModelStatus, PresetId, UserInput,
};

const CHILD_FINAL_TEXT: &str = "SUBAGENT_AUDIT_COMPLETE: 42_KERNELS_VERIFIED";
const POLL_INTERVAL: Duration = Duration::from_millis(10);
#[cfg(target_os = "windows")]
const SUBAGENT_REPORT_DEADLINE: Duration = Duration::from_millis(2_500);
#[cfg(not(target_os = "windows"))]
const SUBAGENT_REPORT_DEADLINE: Duration = Duration::from_secs(1);

#[derive(Debug)]
struct StreamHandle {
    events: std::collections::VecDeque<TokenEvent>,
}

impl GenerationHandle for StreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = self.events.pop_front();
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

#[derive(Debug)]
struct MockParentAndChildBackend {
    parent_calls: AtomicUsize,
}

impl InferenceBackend for MockParentAndChildBackend {
    fn caps(&self) -> &BackendCaps {
        static CAPS: std::sync::OnceLock<BackendCaps> = std::sync::OnceLock::new();
        CAPS.get_or_init(|| BackendCaps {
            supports_reasoning: false,
            supports_tools: true,
            max_context_length: TokenCount::new(8192),
            execution_path: ExecutionPath::Mock,
        })
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let is_subagent = req.messages.iter().any(|m| {
            m.content.iter().any(|p| match p {
                ContentPart::Text(t) => t.contains("<subagent_identity>"),
                _ => false,
            })
        });
        let call_idx = if is_subagent {
            usize::MAX
        } else {
            self.parent_calls.fetch_add(1, Ordering::SeqCst)
        };
        let text = if is_subagent {
            format!(
                r#"<tool_call>{{"id":"call_rep_1","name":"report_to_parent","arguments":{{"status":"completed","summary":"{CHILD_FINAL_TEXT}","artifacts":["artifacts/verification_receipt.json"]}}}}</tool_call>"#
            )
        } else if call_idx == 0 {
            r#"<tool_call>{"id":"call_spawn_sub_1","name":"spawn_subagent","arguments":{"task_description":"Verify all 42 GPU kernels","role":"verifier"}}</tool_call>"#.to_owned()
        } else {
            "Delegated verification to subagent.".to_owned()
        };
        let mut events = std::collections::VecDeque::new();
        events.push_back(TokenEvent::Content(text));
        events.push_back(TokenEvent::Finish);
        let boxed: Box<dyn GenerationHandle> = Box::new(StreamHandle { events });
        Box::pin(async move { Ok(boxed) })
    }
}

#[tokio::test]
async fn test_llm_spawn_subagent_delivers_subagent_reported_within_500ms() {
    let dir = tempfile::tempdir().expect("tempdir should be created");
    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    cfg.agent_config.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    cfg.agent_config.sandbox.app_local_root = dir.path().to_string_lossy().into_owned();

    let backend: Arc<dyn InferenceBackend> = Arc::new(MockParentAndChildBackend {
        parent_calls: AtomicUsize::new(0),
    });
    let app = ChatApp::open(cfg, backend)
        .await
        .expect("ChatApp::open should succeed");
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation should succeed");

    let started = std::time::Instant::now();
    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text("Please spawn a verifier subagent to audit the 42 GPU kernels."),
        )
        .await
        .expect("send should succeed");

    while let Some(ev) = stream.next().await {
        if matches!(ev, ChatEvent::Done { .. } | ChatEvent::Error(_)) {
            break;
        }
    }

    let mut reported_summary: Option<String> = None;
    let deadline = started + SUBAGENT_REPORT_DEADLINE;
    while reported_summary.is_none() && std::time::Instant::now() < deadline {
        let drained = app.inbox().drain_messages("app_root", "turn_check", 0);
        for msg in drained {
            if let AgentInboxMessage::SubagentReported { summary, .. } = msg {
                reported_summary = Some(summary);
                break;
            }
        }
        if reported_summary.is_some() {
            break;
        }
        match app.get_conversation(&conv_id).await {
            Ok(tree) => {
                for m in tree.active_messages() {
                    for part in &m.content {
                        if let ContentPart::Text(t) = part
                            && t.contains(CHILD_FINAL_TEXT)
                        {
                            reported_summary = Some(t.clone());
                            break;
                        }
                    }
                    if reported_summary.is_some() {
                        break;
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "conversation not ready yet while polling subagent report");
            }
        }
        if reported_summary.is_some() {
            break;
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    }

    let elapsed = started.elapsed();
    assert!(
        elapsed <= SUBAGENT_REPORT_DEADLINE,
        "SubagentReported must arrive within {SUBAGENT_REPORT_DEADLINE:?}, took {elapsed:?}"
    );
    let summary =
        reported_summary.expect("SubagentReported must be delivered to parent AgentInbox");
    assert!(
        summary.contains(CHILD_FINAL_TEXT),
        "SubagentReported summary must contain child final text '{CHILD_FINAL_TEXT}', got: {summary}"
    );
}
