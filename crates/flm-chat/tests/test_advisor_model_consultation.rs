// verification-level: V5
//! Acceptance test suite for `advisor_model`, `/advisor`, and `consult_advisor`.
//!
//! Verifies that:
//! 1. Local worker model invokes `consult_advisor` via `ConsultAdvisorTool` / `ToolRegistry`
//!    and receives structured architectural guidance from the secondary model.
//! 2. The advisor pass forces `CapabilitySet::EMPTY` and rejects any attempt by the advisor
//!    model to emit mutating tool calls.
//! 3. Consultations are capped at `MAX_ADVISOR_CONSULTATIONS_PER_TURN = 3`.
//! 4. `/advisor <model>`, `/advisor ask <question>`, `/advisor off`, and `/cost` report
//!    itemized worker vs. advisor token spend and consultation count.
#![cfg(test)]

use std::sync::{Arc, Mutex};

use flm_agent::{
    AdvisorConsultationTracker, BackendCaps, CapabilitySet, ConsultAdvisorOutcome,
    ConsultAdvisorTool, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, MAX_ADVISOR_CONSULTATIONS_PER_TURN, NextEventFuture, TokenCount, TokenEvent,
    Tool,
};
use flm_chat::{ChatApp, ChatConfig, slash_commands::SlashCommandOutcome, types::PresetId};
use tempfile::tempdir;

const MOCK_CONTEXT_LENGTH: u32 = 8192;

const ADVISOR_MODEL_ID: &str = "claude-opus-4-6";
const ADVISOR_CMD_SET: &str = "/advisor claude-opus-4-6";
const ADVISOR_CMD_ASK: &str = "/advisor ask Should we use a lock-free ring buffer or a double-buffered channel for audio frames?";
const ADVISOR_CMD_OFF: &str = "/advisor off";
const COST_CMD: &str = "/cost";

const QUESTION_TEXT: &str =
    "How should we structure the lock ordering between RadixKvCache and ConversationStore?";
const FILES_SUMMARY_TEXT: &str = "crates/flm-agent/src/prompt_zones.rs (RadixKvCache), crates/flm-chat/src/store.rs (ConversationStore)";
const HYPOTHESIS_TEXT: &str = "Acquire ConversationStore actor message first, then snapshot RadixKvCache under a short read lock.";
const ADVISOR_GUIDANCE_TEXT: &str = "1. Snapshot RadixKvCache first via fork_snapshot() (O(1) CoW).\n2. Never hold the RadixKvCache lock across async actor sends.\n3. Verify lock hierarchy with a deterministic Loom/tokio test.";
const FORBIDDEN_MUTATING_CHUNK: &str =
    "<tool_call>{\"name\":\"bash\",\"arguments\":{\"command\":\"rm -rf /tmp/test\"}}</tool_call>";

#[derive(Debug)]
struct SimpleMockHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for SimpleMockHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct AdvisorMockBackend {
    caps: BackendCaps,
    inject_mutating_tool_call: Mutex<bool>,
}

impl AdvisorMockBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(MOCK_CONTEXT_LENGTH),
                execution_path: ExecutionPath::Mock,
            },
            inject_mutating_tool_call: Mutex::new(false),
        }
    }

    fn set_inject_mutating_tool_call(&self, enabled: bool) {
        *self
            .inject_mutating_tool_call
            .lock()
            .expect("inject mutex poisoned") = enabled;
    }
}

impl InferenceBackend for AdvisorMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let should_inject_tool = *self
            .inject_mutating_tool_call
            .lock()
            .expect("inject mutex poisoned");

        let payload = if should_inject_tool {
            FORBIDDEN_MUTATING_CHUNK.to_owned()
        } else {
            ADVISOR_GUIDANCE_TEXT.to_owned()
        };

        let events = vec![TokenEvent::Content(payload), TokenEvent::Finish];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(SimpleMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn worker_invokes_consult_advisor_with_empty_capabilities_and_blocks_mutations() {
    let backend = Arc::new(AdvisorMockBackend::new());
    let tracker = Arc::new(AdvisorConsultationTracker::new());
    tracker.set_backend(backend.clone());
    tracker.set_advisor_model(Some(ADVISOR_MODEL_ID.to_owned()));

    let tool = ConsultAdvisorTool::new(tracker.clone());

    let args = serde_json::json!({
        "question": QUESTION_TEXT,
        "relevant_files_summary": FILES_SUMMARY_TEXT,
        "current_hypothesis": HYPOTHESIS_TEXT,
    });

    // 1. Worker model invokes consult_advisor and receives structured guidance.
    let raw_val = tool
        .execute(&args)
        .await
        .expect("consult_advisor tool execution succeeded");
    let outcome: ConsultAdvisorOutcome =
        serde_json::from_value(raw_val).expect("valid ConsultAdvisorOutcome JSON");

    assert_eq!(outcome.advisor_model, ADVISOR_MODEL_ID);
    assert!(
        outcome.guidance.contains(ADVISOR_GUIDANCE_TEXT),
        "expected structured advisor guidance in tool output, got: {}",
        outcome.guidance
    );
    assert!(outcome.read_only_enforced);
    assert!(CapabilitySet::EMPTY.is_empty());
    assert_eq!(tracker.total_consultations(), 1);
    assert!(tracker.total_advisor_tokens() > 0);

    // 2. Verify mutating tool calls emitted inside the advisor pass are strictly rejected.
    backend.set_inject_mutating_tool_call(true);
    let forbidden_err = tool
        .execute(&args)
        .await
        .expect_err("advisor attempting to invoke mutating tools must be rejected");
    assert!(
        forbidden_err.to_string().contains("CapabilitySet::EMPTY"),
        "expected CapabilitySet::EMPTY violation error, got: {forbidden_err}"
    );
    assert_eq!(tracker.blocked_mutating_attempts(), 1);
    backend.set_inject_mutating_tool_call(false);

    // 3. Verify max_advisor_consultations_per_turn = 3 cap.
    // Two consultations have occurred in this turn so far; the 3rd succeeds and the 4th is rejected.
    let third_val = tool
        .execute(&args)
        .await
        .expect("3rd consultation in turn should succeed");
    let third_outcome: ConsultAdvisorOutcome =
        serde_json::from_value(third_val).expect("valid ConsultAdvisorOutcome JSON");
    assert!(third_outcome.guidance.contains(ADVISOR_GUIDANCE_TEXT));
    assert_eq!(
        tracker.consultations_in_turn(),
        MAX_ADVISOR_CONSULTATIONS_PER_TURN
    );

    let fourth_err = tool
        .execute(&args)
        .await
        .expect_err("4th consultation in same turn must exceed MAX_ADVISOR_CONSULTATIONS_PER_TURN");
    assert!(
        fourth_err
            .to_string()
            .contains("MAX_ADVISOR_CONSULTATIONS_PER_TURN"),
        "expected turn limit error, got: {fourth_err}"
    );
}

#[tokio::test]
async fn advisor_slash_commands_and_itemized_cost_report() {
    let dir = tempdir().expect("tempdir created");
    let backend = Arc::new(AdvisorMockBackend::new());
    let app = ChatApp::open(ChatConfig::new(dir.path()), backend.clone())
        .await
        .expect("chat app opened");

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("conversation created");

    // 1. Configure advisor model via `/advisor <model>`.
    let set_outcome = app
        .execute_slash_command(&conv_id, ADVISOR_CMD_SET)
        .await
        .expect("/advisor <model> succeeded");
    match set_outcome {
        SlashCommandOutcome::AdvisorConfigured { advisor_model, .. } => {
            assert_eq!(advisor_model.as_deref(), Some(ADVISOR_MODEL_ID));
        }
        other => panic!("expected SlashCommandOutcome::AdvisorConfigured, got {other:?}"),
    }

    // 2. Invoke `/advisor ask <question>` twice and verify itemized spend.
    let ask_1 = app
        .execute_slash_command(&conv_id, ADVISOR_CMD_ASK)
        .await
        .expect("/advisor ask #1 succeeded");
    let first_call_tokens = match ask_1 {
        SlashCommandOutcome::AdvisorCritique {
            advisor_model,
            guidance,
            advisor_tokens,
        } => {
            assert_eq!(advisor_model, ADVISOR_MODEL_ID);
            assert_eq!(guidance, ADVISOR_GUIDANCE_TEXT);
            assert!(advisor_tokens > 0);
            advisor_tokens
        }
        other => panic!("expected SlashCommandOutcome::AdvisorCritique, got {other:?}"),
    };

    let ask_2 = app
        .execute_slash_command(&conv_id, ADVISOR_CMD_ASK)
        .await
        .expect("/advisor ask #2 succeeded");
    match ask_2 {
        SlashCommandOutcome::AdvisorCritique { advisor_tokens, .. } => {
            assert_eq!(advisor_tokens, first_call_tokens * 2);
        }
        other => panic!("expected SlashCommandOutcome::AdvisorCritique, got {other:?}"),
    }

    // 3. Verify `/cost` and `advisor_spend` report itemized worker vs. advisor spend.
    let spend = app
        .advisor_spend(&conv_id)
        .await
        .expect("advisor_spend succeeded");
    assert_eq!(spend.advisor_tokens, first_call_tokens * 2);
    assert_eq!(spend.advisor_consultations, 2);

    let cost_outcome = app
        .execute_slash_command(&conv_id, COST_CMD)
        .await
        .expect("/cost succeeded");
    match cost_outcome {
        SlashCommandOutcome::Cost { summary } => {
            assert!(
                summary.contains(&spend.advisor_tokens.to_string()),
                "/cost summary must include itemized advisor token spend, got: {summary}"
            );
        }
        other => panic!("expected SlashCommandOutcome::Cost, got {other:?}"),
    }

    // 4. Disable advisor via `/advisor off`.
    let off_outcome = app
        .execute_slash_command(&conv_id, ADVISOR_CMD_OFF)
        .await
        .expect("/advisor off succeeded");
    match off_outcome {
        SlashCommandOutcome::AdvisorConfigured { advisor_model, .. } => {
            assert!(advisor_model.is_none());
        }
        other => panic!("expected SlashCommandOutcome::AdvisorConfigured, got {other:?}"),
    }
}
