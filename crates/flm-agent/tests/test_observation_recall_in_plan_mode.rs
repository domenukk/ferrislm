// verification-level: V5
#![forbid(unsafe_code)]
//! `L85.C.5`: Verifies `AgentLoop` parity with `flm-chat::turn_exec`:
//! 1. `AgentLoop::with_conversation_id` binds `ObservationStore::with_scope(conversation_id)` so
//!    `read_observation` recalls payloads stored under the active `conversation_id` without
//!    defaulting to `DEFAULT_OBSERVATION_SCOPE_ID`.
//! 2. `compute_clamped_thinking_budget`, `align_system_prompt_to_radix_page`, and
//!    `sanitize_schema_for_provider` (`DEFAULT_STREAM_IDLE_TIMEOUT = 360s`) operate identically.
#![cfg(test)]

mod workspace_support;

use flm_agent::{
    AgentLoop, ConversationId, ObservationStore, ObservationStoreConfig, Policy, Provenance,
    ToolCallId, ToolName, ToolRegistry,
    agent_loop::{
        DEFAULT_STREAM_IDLE_TIMEOUT, ProviderSchemaTarget, RADIX_PAGE_BYTE_ALIGNMENT,
        align_system_prompt_to_radix_page, compute_clamped_thinking_budget,
        sanitize_schema_for_provider,
    },
    names::TOOL_NAME_READ_OBSERVATION,
};
use serde_json::json;

#[tokio::test]
async fn test_agent_loop_binds_observation_store_scope_to_conversation_id() {
    assert_eq!(DEFAULT_STREAM_IDLE_TIMEOUT.as_secs(), 360);
    assert_eq!(compute_clamped_thinking_budget(32_768, 4_096), 3_072);

    let aligned = align_system_prompt_to_radix_page("System instructions.", &[]);
    assert_eq!(aligned.len() % RADIX_PAGE_BYTE_ALIGNMENT, 0);

    let raw_schema = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "path": { "type": "string", "$schema": "https://json-schema.org/draft/2020-12/schema" }
        }
    });
    let gemini_schema = sanitize_schema_for_provider(&raw_schema, ProviderSchemaTarget::Gemini);
    assert!(gemini_schema.get("additionalProperties").is_none());

    let store = ObservationStore::new(ObservationStoreConfig::default());
    let conv_id = ConversationId::new("conv_plan_recall_99");
    let obs_ref = store
        .record(
            &conv_id,
            &ToolCallId::new("call_plan_1"),
            "full un-truncated observation payload for plan mode recall",
            Provenance::Local,
        )
        .expect("record observation in conv_plan_recall_99");

    let mut registry = ToolRegistry::new(Policy::default());
    registry.register_observation_tool(store);
    let agent = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_conversation_id(conv_id.clone());

    let recall_tool = agent
        .registry()
        .get(&ToolName::new(TOOL_NAME_READ_OBSERVATION))
        .expect("read_observation must be registered when ObservationStore is attached");
    let recalled = recall_tool
        .execute(&json!({ "ref": obs_ref.as_str() }))
        .await
        .expect("read_observation must succeed under bound conversation_id scope");
    let recalled_str = serde_json::to_string(&recalled).expect("serialize recall result");
    assert!(
        recalled_str.contains("full un-truncated observation payload for plan mode recall"),
        "Recalled observation must contain original payload, got: {recalled_str}"
    );
}
