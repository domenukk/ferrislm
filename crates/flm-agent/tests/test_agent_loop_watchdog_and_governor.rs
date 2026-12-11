// verification-level: V2
//! Acceptance tests for `L83.D.5`:
//! 1. `AgentLoop` aborts a stalled stream after `DEFAULT_STREAM_IDLE_TIMEOUT` (or configured `with_stream_idle_timeout`)
//!    while preserving partial assistant tokens in `outcome.messages`.
//! 2. `compute_clamped_thinking_budget` and `AgentLoop::effective_thinking_budget` clamp `thinking_budget`
//!    to `min(max_context / 4, remaining_tokens - 1024)` identically to `ChatApp`.
//! 3. `align_system_prompt_to_radix_page` aligns system prompt + tools to `RADIX_PAGE_TOKEN_ALIGNMENT` (`64` tokens = `256` B),
//!    and `sanitize_schema_for_provider` strips unsupported schema keywords.
#![cfg(test)]

mod workspace_support;

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    AgentLoop, BackendCaps, ContentPart, ExecutionPath, FinishReason, GenerateFuture,
    GenerateRequest, GenerationHandle, InferenceBackend, Message, NextEventFuture, Role,
    TokenCount, TokenEvent,
    agent_loop::{
        DEFAULT_STREAM_IDLE_TIMEOUT, ProviderSchemaTarget, RADIX_PAGE_BYTE_ALIGNMENT,
        RADIX_PAGE_TOKEN_ALIGNMENT, align_system_prompt_to_radix_page,
        compute_clamped_thinking_budget, sanitize_schema_for_provider,
    },
    registry::ToolRegistry,
};

#[derive(Debug)]
struct StallingStreamHandle {
    step: AtomicUsize,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for StallingStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let current = self.step.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            match current {
                0 => Some(TokenEvent::Reasoning("analyzing request...".to_owned())),
                1 => Some(TokenEvent::Content(
                    "partial assistant response ".to_owned(),
                )),
                _ => {
                    // Stall longer than the configured stream_idle_timeout
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    Some(TokenEvent::Content("unreachable after watchdog".to_owned()))
                }
            }
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct StallingMockBackend {
    caps: BackendCaps,
    aborted: Arc<AtomicBool>,
    last_max_tokens: Arc<AtomicUsize>,
}

impl InferenceBackend for StallingMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        if let Some(mt) = req.max_tokens {
            self.last_max_tokens
                .store(mt.get() as usize, Ordering::SeqCst);
        }
        let aborted = Arc::clone(&self.aborted);
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(StallingStreamHandle {
                step: AtomicUsize::new(0),
                aborted,
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_agent_loop_stream_idle_watchdog_aborts_stalled_stream_and_preserves_partial_tokens() {
    assert_eq!(DEFAULT_STREAM_IDLE_TIMEOUT, Duration::from_mins(6));
    assert_eq!(RADIX_PAGE_TOKEN_ALIGNMENT, 64);

    let aborted = Arc::new(AtomicBool::new(false));
    let last_max_tokens = Arc::new(AtomicUsize::new(0));
    let backend = StallingMockBackend {
        caps: BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: TokenCount::new(32_768),
            execution_path: ExecutionPath::CpuReference,
        },
        aborted: Arc::clone(&aborted),
        last_max_tokens: Arc::clone(&last_max_tokens),
    };

    let registry = ToolRegistry::default();
    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_system_prompt("You are a helpful local assistant.")
        .with_thinking(true)
        .with_max_tokens(TokenCount::new(4096))
        .with_stream_idle_timeout(Duration::from_millis(40));

    // 1. Verify thinking_budget governor clamping (`min(32768 / 4, 4096 - 1024) = min(8192, 3072) = 3072`)
    assert_eq!(
        compute_clamped_thinking_budget(32_768, 4_096),
        3_072,
        "compute_clamped_thinking_budget must clamp to min(max_context / 4, remaining_tokens - 1024)"
    );
    assert_eq!(agent_loop.effective_thinking_budget(&backend), 3_072);

    // 2. Run AgentLoop against the stalling stream and verify watchdog abort + partial token preservation
    let outcome = agent_loop
        .run(&backend, vec![Message::user("Explain quantum computing")])
        .await;

    assert_eq!(
        outcome.finish_reason,
        FinishReason::Timeout,
        "stalled stream must terminate with FinishReason::Timeout after stream_idle_timeout"
    );
    assert!(
        aborted.load(Ordering::SeqCst),
        "GenerationHandle::abort() must be called when stream_idle_timeout expires"
    );

    // Verify system prompt was aligned to RADIX_PAGE_BYTE_ALIGNMENT (256 bytes = 64 tokens)
    let sys_msg = outcome
        .messages
        .iter()
        .find(|m| m.role == Role::System)
        .expect("system prompt message inserted");
    let sys_text = match &sys_msg.content[0] {
        ContentPart::Text(t) => t.as_str(),
        other => panic!("expected ContentPart::Text in system message, got {other:?}"),
    };
    let aligned_check =
        align_system_prompt_to_radix_page(sys_text, &agent_loop.registry().tool_specs());
    assert_eq!(
        sys_text.len(),
        aligned_check.len(),
        "system prompt + tools must be aligned to RADIX_PAGE_BYTE_ALIGNMENT ({RADIX_PAGE_BYTE_ALIGNMENT} B)"
    );

    // Verify partial assistant tokens emitted before the stall were preserved in `outcome.messages`
    let partial_asst = outcome
        .messages
        .iter()
        .find(|m| m.role == Role::Assistant)
        .expect("partial assistant message must be preserved in outcome.messages on idle timeout");
    let has_partial_text = partial_asst
        .content
        .iter()
        .any(|p| matches!(p, ContentPart::Text(t) if t.contains("partial assistant response")));
    let has_partial_reasoning = partial_asst
        .content
        .iter()
        .any(|p| matches!(p, ContentPart::Reasoning(r) if r.contains("analyzing request")));
    assert!(
        has_partial_text && has_partial_reasoning,
        "partial content and reasoning chunks must be preserved on watchdog timeout: {:?}",
        partial_asst.content
    );
}

#[test]
fn test_schema_sanitizer_in_flm_agent_resolves_defs_and_strips_unsupported_fields() {
    let raw_schema = serde_json::json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "$defs": {
            "Location": {
                "type": "object",
                "properties": {
                    "city": { "type": "string", "default": "Zurich" }
                }
            }
        },
        "type": "object",
        "properties": {
            "loc": { "$ref": "#/$defs/Location" }
        }
    });

    let gemini_clean = sanitize_schema_for_provider(&raw_schema, ProviderSchemaTarget::Gemini);
    assert!(gemini_clean.get("$schema").is_none());
    assert!(gemini_clean.get("$defs").is_none());
    let loc_prop = &gemini_clean["properties"]["loc"];
    assert_eq!(loc_prop["type"], "object");
    assert!(loc_prop["properties"]["city"].get("default").is_none());
}
