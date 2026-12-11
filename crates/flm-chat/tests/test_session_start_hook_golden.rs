// verification-level: V4
#![forbid(unsafe_code)]
//! Golden tests for `SessionStart { resumed, action }` hook event payload (`L69.E.4`).
//!
//! Acceptance: Verifies exact byte-level golden serialization and deserialization
//! for fresh session starts and every degradation ladder resumption action
//! (`docs/design/persistence_and_resume.md §4.2`).
#![cfg(test)]

use flm_chat::{
    DegradationAction, ResumePromptReason, SessionStart, SessionStartPayload,
    make_session_start_payload,
};

const GOLDEN_FRESH: &str = r#"{"resumed":false,"action":null}"#;
const GOLDEN_CONTINUE_OUTPUT_WITH_KV: &str =
    r#"{"resumed":true,"action":"continue_output_with_kv"}"#;
const GOLDEN_CONTINUE_OUTPUT_PREFILL: &str =
    r#"{"resumed":true,"action":"continue_output_prefill"}"#;
const GOLDEN_REISSUE_TOOL_CALL: &str = r#"{"resumed":true,"action":"reissue_tool_call"}"#;
const GOLDEN_RESUME_PROMPT: &str = r#"{"resumed":true,"action":"resume_prompt"}"#;
const GOLDEN_MARK_INTERRUPTED: &str = r#"{"resumed":true,"action":"mark_interrupted"}"#;

#[test]
fn test_session_start_hook_payload_golden_serialization() {
    let cases: &[(SessionStartPayload, &str)] = &[
        (SessionStartPayload::fresh(), GOLDEN_FRESH),
        (make_session_start_payload(false, None), GOLDEN_FRESH),
        (
            DegradationAction::ContinueOutputWithKv.to_session_start_payload(),
            GOLDEN_CONTINUE_OUTPUT_WITH_KV,
        ),
        (
            make_session_start_payload(true, Some(DegradationAction::ContinueOutputWithKv)),
            GOLDEN_CONTINUE_OUTPUT_WITH_KV,
        ),
        (
            DegradationAction::ContinueOutputPrefill.to_session_start_payload(),
            GOLDEN_CONTINUE_OUTPUT_PREFILL,
        ),
        (
            make_session_start_payload(true, Some(DegradationAction::ContinueOutputPrefill)),
            GOLDEN_CONTINUE_OUTPUT_PREFILL,
        ),
        (
            DegradationAction::ReissueToolCall.to_session_start_payload(),
            GOLDEN_REISSUE_TOOL_CALL,
        ),
        (
            make_session_start_payload(true, Some(DegradationAction::ReissueToolCall)),
            GOLDEN_REISSUE_TOOL_CALL,
        ),
        (
            DegradationAction::ResumePrompt {
                reason: ResumePromptReason::Policy,
            }
            .to_session_start_payload(),
            GOLDEN_RESUME_PROMPT,
        ),
        (
            DegradationAction::ResumePrompt {
                reason: ResumePromptReason::ModelChanged,
            }
            .to_session_start_payload(),
            GOLDEN_RESUME_PROMPT,
        ),
        (
            DegradationAction::ResumePrompt {
                reason: ResumePromptReason::PrefixKeyMismatch,
            }
            .to_session_start_payload(),
            GOLDEN_RESUME_PROMPT,
        ),
        (
            DegradationAction::ResumePrompt {
                reason: ResumePromptReason::NonIdempotentTool,
            }
            .to_session_start_payload(),
            GOLDEN_RESUME_PROMPT,
        ),
        (
            DegradationAction::MarkInterrupted.to_session_start_payload(),
            GOLDEN_MARK_INTERRUPTED,
        ),
        (
            make_session_start_payload(true, Some(DegradationAction::MarkInterrupted)),
            GOLDEN_MARK_INTERRUPTED,
        ),
    ];

    for (payload, expected_golden) in cases {
        let serialized =
            serde_json::to_string(payload).expect("SessionStartPayload must serialize to JSON");
        assert_eq!(
            serialized, *expected_golden,
            "Serialized payload must match golden JSON bit-for-bit"
        );
    }
}

#[test]
fn test_session_start_hook_payload_golden_deserialization() {
    // 1. Full golden JSON with null action
    let parsed: SessionStart =
        serde_json::from_str(GOLDEN_FRESH).expect("Must parse golden fresh session start JSON");
    assert_eq!(parsed, SessionStartPayload::fresh());
    assert!(!parsed.resumed);
    assert_eq!(parsed.action, None);

    // 2. Compact JSON where action key is omitted (backward compatibility)
    let compact_fresh = r#"{"resumed":false}"#;
    let parsed_compact: SessionStart = serde_json::from_str(compact_fresh)
        .expect("Must parse compact fresh session start JSON without action");
    assert_eq!(parsed_compact, SessionStartPayload::fresh());

    // 3. Resumed with continue_output_with_kv
    let parsed_kv: SessionStart = serde_json::from_str(GOLDEN_CONTINUE_OUTPUT_WITH_KV)
        .expect("Must parse golden continue output with kv");
    assert!(parsed_kv.resumed);
    assert_eq!(parsed_kv.action.as_deref(), Some("continue_output_with_kv"));

    // 4. Resumed with continue_output_prefill
    let parsed_prefill: SessionStart = serde_json::from_str(GOLDEN_CONTINUE_OUTPUT_PREFILL)
        .expect("Must parse golden continue output prefill");
    assert!(parsed_prefill.resumed);
    assert_eq!(
        parsed_prefill.action.as_deref(),
        Some("continue_output_prefill")
    );

    // 5. Resumed with reissue_tool_call
    let parsed_tool: SessionStart = serde_json::from_str(GOLDEN_REISSUE_TOOL_CALL)
        .expect("Must parse golden reissue tool call");
    assert!(parsed_tool.resumed);
    assert_eq!(parsed_tool.action.as_deref(), Some("reissue_tool_call"));

    // 6. Resumed with resume_prompt
    let parsed_prompt: SessionStart =
        serde_json::from_str(GOLDEN_RESUME_PROMPT).expect("Must parse golden resume prompt");
    assert!(parsed_prompt.resumed);
    assert_eq!(parsed_prompt.action.as_deref(), Some("resume_prompt"));

    // 7. Resumed with mark_interrupted
    let parsed_interrupted: SessionStart =
        serde_json::from_str(GOLDEN_MARK_INTERRUPTED).expect("Must parse golden mark interrupted");
    assert!(parsed_interrupted.resumed);
    assert_eq!(
        parsed_interrupted.action.as_deref(),
        Some("mark_interrupted")
    );
}

#[test]
fn test_session_start_hook_payload_action_names() {
    assert_eq!(
        DegradationAction::MarkInterrupted.action_name(),
        "mark_interrupted"
    );
    assert_eq!(
        DegradationAction::ResumePrompt {
            reason: ResumePromptReason::Policy
        }
        .action_name(),
        "resume_prompt"
    );
    assert_eq!(
        DegradationAction::ReissueToolCall.action_name(),
        "reissue_tool_call"
    );
    assert_eq!(
        DegradationAction::ContinueOutputWithKv.action_name(),
        "continue_output_with_kv"
    );
    assert_eq!(
        DegradationAction::ContinueOutputPrefill.action_name(),
        "continue_output_prefill"
    );
}
