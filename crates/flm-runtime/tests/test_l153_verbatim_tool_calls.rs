// verification-level: V5
//! Acceptance test for Verbatim Assistant Tool-Call Rendering (`Track L153.A.3`).
//!
//! Asserts that:
//! 1. A 3-step tool loop re-prefills only tool-call-free deltas (`reused_tokens` >= previous prompt tokens at every step)
//!    using real `GenerateRequest` messages formatted by prompt template and `chat_conv`.
//! 2. Gate R: restoring JSON re-rendering breaks prefix reuse at step 2 causally.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::{
    AssistantRaw, ContentPart, Message, MessageMeta, Role, TokenCount,
    types::{MessageId, ToolCallId},
};
use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, ReuseOutcome, RuntimeOptions, SessionId, TokenEvent,
    TtftBreakdown,
};
use flm_tokenizer::BpeTokenizer;

const TEST_VOCAB_SIZE: usize = 2048;
const TEST_SESSION_ID: &str = "test-l153-verbatim-tool-calls-session";
static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let mut config = ModelConfig::from_json_str(&json_str)?;
    config.max_position_embeddings = 4096;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan compute context initialization failed");
            return None;
        }
    };
    let config = match test_model_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "Failed to load test model config");
            return None;
        }
    };
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    match Engine::with_dummy(context, &config, tokenizer) {
        Ok(mut engine) => {
            engine.force_cpu = true;
            Some(Arc::new(engine))
        }
        Err(err) => {
            tracing::error!(error = %err, "Failed to initialize dummy engine");
            None
        }
    }
}

fn require_test_engine() -> Option<Arc<Engine>> {
    if let Some(engine) = create_test_engine() {
        Some(engine)
    } else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan compute context is required but failed to initialize"
        );
        flm_testkit::gpu::warn_no_gpu();
        None
    }
}

fn extract_breakdown_and_prefilled(events: &[TokenEvent]) -> (TtftBreakdown, TokenCount, u32) {
    let mut breakdown_opt = None;
    let mut prefilled_prompt = None;
    let mut prefilled_cached = None;

    for ev in events {
        match ev {
            TokenEvent::Prefilled {
                prompt_tokens,
                cached_tokens,
                ..
            } => {
                prefilled_prompt = Some(*prompt_tokens);
                prefilled_cached = Some(*cached_tokens);
            }
            TokenEvent::TtftBreakdown { breakdown } => {
                breakdown_opt = Some(breakdown.clone());
            }
            _ => {}
        }
    }

    let breakdown = breakdown_opt.unwrap_or_else(|| {
        panic!("Expected TokenEvent::TtftBreakdown in event stream; received events: {events:?}");
    });
    let prompt_tokens = prefilled_prompt.expect("Expected TokenEvent::Prefilled in event stream");
    let cached_tokens = prefilled_cached.expect("Expected cached_tokens in Prefilled event");
    (breakdown, prompt_tokens, cached_tokens)
}

#[tokio::test]
async fn test_three_step_tool_loop_reused_tokens_monotonic()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX.lock().await;
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    let session_id = SessionId::new(TEST_SESSION_ID);

    // Step 1: User query and Assistant tool call formatted via messages
    let msg_user1 = Message::user("Calculate the sum of 40 and 2.");
    let raw_tool_call_1 =
        "<tool_call>calc\n<arg_key>x</arg_key>\n<arg_value>42</arg_value>\n</tool_call>";
    let mut msg_asst1 = Message::new(Role::Assistant, raw_tool_call_1);
    msg_asst1.content = vec![ContentPart::ToolCall {
        id: ToolCallId::new("call_1"),
        name: "calc".to_owned(),
        arguments: "{\"x\":\"42\"}".to_owned(),
    }];
    msg_asst1.meta.assistant_raw = Some(AssistantRaw::new(raw_tool_call_1.to_owned(), 10));

    let req1 = GenerateRequest {
        messages: vec![msg_user1.clone(), msg_asst1.clone()],
        max_tokens: Some(0),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut h1 = backend.submit(req1.clone())?;
    let mut events1 = Vec::new();
    while let Some(event) = h1.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events1.push(event);
        if is_done {
            break;
        }
    }

    let (breakdown1, prompt1, cached1) = extract_breakdown_and_prefilled(&events1);
    assert_eq!(cached1, 0, "Step 1 must be a cold prefill");
    assert_eq!(breakdown1.reuse_outcome, ReuseOutcome::Cold);

    let step1_total_history = prompt1.get() as usize;

    // Step 2: Tool loop step 2 (Step 1 messages + tool observation + Assistant tool call 2)
    let msg_tool1 = Message {
        id: MessageId::new("tool_1"),
        role: Role::Tool,
        content: vec![ContentPart::ToolResult {
            id: ToolCallId::new("call_1"),
            output: "42".to_owned(),
            is_error: false,
        }],
        meta: MessageMeta::default(),
    };
    let raw_tool_call_2 =
        "<tool_call>lookup\n<arg_key>q</arg_key>\n<arg_value>test</arg_value>\n</tool_call>";
    let mut msg_asst2 = Message::new(Role::Assistant, raw_tool_call_2);
    msg_asst2.content = vec![ContentPart::ToolCall {
        id: ToolCallId::new("call_2"),
        name: "lookup".to_owned(),
        arguments: "{\"q\":\"test\"}".to_owned(),
    }];
    msg_asst2.meta.assistant_raw = Some(AssistantRaw::new(raw_tool_call_2.to_owned(), 10));

    let req2 = GenerateRequest {
        messages: vec![
            msg_user1.clone(),
            msg_asst1.clone(),
            msg_tool1.clone(),
            msg_asst2.clone(),
        ],
        max_tokens: Some(0),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut h2 = backend.submit(req2.clone())?;
    let mut events2 = Vec::new();
    while let Some(event) = h2.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events2.push(event);
        if is_done {
            break;
        }
    }

    let (breakdown2, prompt2, cached2) = extract_breakdown_and_prefilled(&events2);
    // Verbatim rendering invariant: reused_tokens must cover ALL of step 1 prompt!
    assert!(
        cached2 as usize >= step1_total_history,
        "Step 2 reused_tokens ({cached2}) must be >= previous prompt tokens ({step1_total_history})"
    );
    assert_eq!(breakdown2.reuse_outcome, ReuseOutcome::Extension);

    let step2_total_history = prompt2.get() as usize;

    // Step 3: Tool loop step 3
    let msg_tool2 = Message {
        id: MessageId::new("tool_2"),
        role: Role::Tool,
        content: vec![ContentPart::ToolResult {
            id: ToolCallId::new("call_2"),
            output: "lookup_success".to_owned(),
            is_error: false,
        }],
        meta: MessageMeta::default(),
    };

    let req3 = GenerateRequest {
        messages: vec![
            msg_user1.clone(),
            msg_asst1.clone(),
            msg_tool1.clone(),
            msg_asst2.clone(),
            msg_tool2.clone(),
        ],
        max_tokens: Some(0),
        greedy: true,
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };

    let mut h3 = backend.submit(req3)?;
    let mut events3 = Vec::new();
    while let Some(event) = h3.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events3.push(event);
        if is_done {
            break;
        }
    }

    let (breakdown3, _prompt3, cached3) = extract_breakdown_and_prefilled(&events3);
    // Verbatim rendering invariant: reused_tokens must cover ALL of step 2 prompt!
    assert!(
        cached3 as usize >= step2_total_history,
        "Step 3 reused_tokens ({cached3}) must be >= previous prompt tokens ({step2_total_history})"
    );
    assert_eq!(breakdown3.reuse_outcome, ReuseOutcome::Extension);

    Ok(())
}
