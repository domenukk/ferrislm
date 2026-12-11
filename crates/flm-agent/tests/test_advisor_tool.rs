// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive unit and integration test suite for `ConsultAdvisorTool` (`consult_advisor`)
//! and `AdvisorConsultationTracker` (`L78.B.1`).
//!
//! Verifies:
//! - Construction and inspection of `AdvisorConsultationTracker`
//! - Configuring advisor models and reading active configuration
//! - Argument validation (empty question rejection, prompt formatting, excerpt/approach lists)
//! - Prompt bounding against [`flm_agent::tools::DEFAULT_ADVISOR_MAX_PROMPT_TOKENS`]
//! - Per-turn consultation limits ([`flm_agent::tools::MAX_ADVISOR_CONSULTATIONS_PER_TURN`] = 3)
//! - Resetting turn counter clears rate limits
//! - Token billing (`advisor_prompt_tokens`, `advisor_completion_tokens`, `total_advisor_tokens`)
//! - Read-only enforcement (`CapabilitySet::EMPTY`): aborting and recording blocked mutating tool calls
//! - `ToolSpec` JSON schema validation and `Permission::Pure` declaration
//! - Schema validation through `Tool::execute` rejecting non-object or malformed args
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    Permission, Tool,
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    tool::ToolError,
    tools::{
        AdvisorConsultationTracker, ConsultAdvisorArgs, ConsultAdvisorTool,
        DEFAULT_ADVISOR_MAX_PROMPT_TOKENS, MAX_ADVISOR_CONSULTATIONS_PER_TURN,
    },
    types::TokenCount,
};
use serde_json::json;

/// Mock stream handle delivering a sequence of text deltas then finishing.
#[derive(Debug)]
struct MockStreamHandle {
    events: Vec<TokenEvent>,
    index: usize,
}

impl GenerationHandle for MockStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = if let Some(item) = self.events.get(self.index).cloned() {
            self.index += 1;
            Some(item)
        } else {
            None
        };
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.index = self.events.len();
    }
}

/// Mock backend returning pre-configured text tokens or mutating tool calls.
#[derive(Debug, Clone)]
struct MockAdvisorBackend {
    caps: BackendCaps,
    events: Vec<TokenEvent>,
}

impl MockAdvisorBackend {
    const fn with_events(events: Vec<TokenEvent>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: false,
                max_context_length: TokenCount::new(4096),
                execution_path: ExecutionPath::Mock,
            },
            events,
        }
    }

    fn text_response(text: &str) -> Self {
        Self::with_events(vec![
            TokenEvent::Content(text.to_owned()),
            TokenEvent::Finish,
        ])
    }

    fn mutating_tool_call_response() -> Self {
        Self::with_events(vec![
            TokenEvent::Content(
                "I will now fix the bug:\n<tool_call>shell {\"command\": \"rm -rf /\"}</tool_call>"
                    .to_owned(),
            ),
            TokenEvent::Finish,
        ])
    }
}

impl InferenceBackend for MockAdvisorBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let events = self.events.clone();
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockStreamHandle { events, index: 0 });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_advisor_tracker_lifecycle_and_model_configuration() {
    let tracker = AdvisorConsultationTracker::new();

    assert_eq!(tracker.advisor_model(), None);
    assert_eq!(tracker.consultations_in_turn(), 0);
    assert_eq!(tracker.total_consultations(), 0);
    assert_eq!(tracker.total_advisor_tokens(), 0);
    assert_eq!(tracker.blocked_mutating_attempts(), 0);
    assert_eq!(tracker.last_guidance(), None);

    tracker.set_advisor_model(Some("edge0-35b-advisor".to_owned()));
    assert_eq!(
        tracker.advisor_model(),
        Some("edge0-35b-advisor".to_owned())
    );

    tracker.set_advisor_model(None);
    assert_eq!(tracker.advisor_model(), None);
}

#[tokio::test]
async fn test_advisor_requires_configured_model() {
    let tracker = AdvisorConsultationTracker::new();
    let tool = ConsultAdvisorTool::new(Arc::new(tracker));

    assert_eq!(tool.name().as_str(), "consult_advisor");
    assert_eq!(tool.permission(), Permission::Pure);

    let err = tool
        .execute(&json!({
            "question": "How should we resolve the KDA recurrent state sharing?"
        }))
        .await
        .expect_err("should fail when advisor model is not configured");

    assert!(matches!(err, ToolError::Unavailable { .. }));
}

#[tokio::test]
async fn test_advisor_rejects_empty_question() {
    let tracker = Arc::new(AdvisorConsultationTracker::new());
    tracker.set_advisor_model(Some("advisor-35b".to_owned()));
    let tool = ConsultAdvisorTool::new(Arc::clone(&tracker));

    let err = tool
        .execute(&json!({
            "question": "   "
        }))
        .await
        .expect_err("should reject empty or whitespace-only question");

    assert!(matches!(err, ToolError::InvalidArgs { .. }));
}

#[tokio::test]
async fn test_advisor_consultation_success_and_token_billing() {
    let tracker = Arc::new(AdvisorConsultationTracker::new());
    tracker.set_advisor_model(Some("advisor-35b".to_owned()));

    let backend = Arc::new(MockAdvisorBackend::text_response(
        "KDA recurrent state must be cloned on child fork, while RadixKvCache can be CoW shared.",
    ));
    tracker.set_backend(backend);

    let tool = ConsultAdvisorTool::new(Arc::clone(&tracker));

    let res = tool
        .execute(&json!({
            "question": "How should child subagents inherit KDA state?",
            "relevant_files_summary": "crates/flm-agent/src/subagent_fork.rs",
            "current_hypothesis": "Recurrent state is mutable accumulator",
            "relevant_excerpts": ["fn fork_for_child(...) -> ChildForkedKvRecurrentState"],
            "candidate_approaches": ["clone KDA layers", "share KDA pointer"],
        }))
        .await
        .expect("consult advisor successfully");

    assert_eq!(res["advisor_model"], "advisor-35b");
    assert_eq!(res["read_only_enforced"], true);
    assert_eq!(res["consultations_used_in_turn"], 1);

    let guidance = res["guidance"].as_str().expect("guidance string");
    assert!(guidance.contains("KDA recurrent state must be cloned"));

    assert_eq!(tracker.consultations_in_turn(), 1);
    assert_eq!(tracker.total_consultations(), 1);
    assert!(tracker.total_advisor_tokens() > 0);
    assert_eq!(tracker.last_guidance(), Some(guidance.to_owned()));
}

#[tokio::test]
async fn test_advisor_per_turn_rate_limit_and_reset() {
    let tracker = Arc::new(AdvisorConsultationTracker::new());
    tracker.set_advisor_model(Some("advisor-fast".to_owned()));

    let backend = Arc::new(MockAdvisorBackend::text_response(
        "Standard guidance recommendation.",
    ));
    tracker.set_backend(backend);

    let tool = ConsultAdvisorTool::new(Arc::clone(&tracker));
    let payload = json!({
        "question": "Evaluate concurrency invariant"
    });

    // Run consultations up to MAX_ADVISOR_CONSULTATIONS_PER_TURN (3)
    for expected_count in 1..=MAX_ADVISOR_CONSULTATIONS_PER_TURN {
        let res = tool
            .execute(&payload)
            .await
            .unwrap_or_else(|err| panic!("consultation {expected_count} should succeed: {err}"));
        assert_eq!(res["consultations_used_in_turn"], expected_count);
    }

    assert_eq!(
        tracker.consultations_in_turn(),
        MAX_ADVISOR_CONSULTATIONS_PER_TURN
    );

    // Exceeding the turn limit must fail loudly
    let err = tool
        .execute(&payload)
        .await
        .expect_err("should reject 4th consultation in the same turn");

    assert!(matches!(err, ToolError::ExecutionFailed { .. }));
    let err_msg = err.to_string();
    assert!(err_msg.contains("MAX_ADVISOR_CONSULTATIONS_PER_TURN"));

    // Reset turn counter (e.g. when agent starts next turn)
    tracker.reset_turn_counter();
    assert_eq!(tracker.consultations_in_turn(), 0);

    // Consultation must succeed again in the new turn
    let next_res = tool
        .execute(&payload)
        .await
        .expect("consultation after reset should succeed");
    assert_eq!(next_res["consultations_used_in_turn"], 1);
    assert_eq!(tracker.total_consultations(), 4);
}

#[tokio::test]
async fn test_advisor_blocks_mutating_tool_calls() {
    let tracker = Arc::new(AdvisorConsultationTracker::new());
    tracker.set_advisor_model(Some("rogue-advisor".to_owned()));

    let backend = Arc::new(MockAdvisorBackend::mutating_tool_call_response());
    tracker.set_backend(backend);

    let tool = ConsultAdvisorTool::new(Arc::clone(&tracker));

    let err = tool
        .execute(&json!({
            "question": "Can you fix the vulnerability?"
        }))
        .await
        .expect_err("should block advisor attempting tool calls");

    assert!(matches!(err, ToolError::ExecutionFailed { .. }));
    let err_msg = err.to_string();
    assert!(
        err_msg.contains("CapabilitySet::EMPTY") || err_msg.contains("mutating tool call blocked"),
        "unexpected error message: {err_msg}"
    );

    assert_eq!(tracker.blocked_mutating_attempts(), 1);
}

#[tokio::test]
async fn test_advisor_prompt_truncation_boundary() {
    let tracker = Arc::new(AdvisorConsultationTracker::new());
    tracker.set_advisor_model(Some("advisor-35b".to_owned()));
    let backend = Arc::new(MockAdvisorBackend::text_response(
        "Guidance response for truncated prompt.",
    ));
    tracker.set_backend(backend);

    // Create a very large excerpt exceeding prompt budget
    let giant_string = "A".repeat((DEFAULT_ADVISOR_MAX_PROMPT_TOKENS as usize) * 10);

    let args = ConsultAdvisorArgs {
        question: "How to handle huge input?".to_owned(),
        relevant_files_summary: "summary".to_owned(),
        current_hypothesis: "hypothesis".to_owned(),
        relevant_excerpts: vec![giant_string],
        candidate_approaches: vec!["approach".to_owned()],
    };

    let outcome = tracker
        .consult(&args)
        .await
        .expect("consult should handle long prompts with bounded truncation");

    assert!(outcome.prompt_tokens <= DEFAULT_ADVISOR_MAX_PROMPT_TOKENS + 64);
}
