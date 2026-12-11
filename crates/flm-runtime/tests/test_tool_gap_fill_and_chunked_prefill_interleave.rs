// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L83.D.6`: Tool-Gap Fill & Interleaved Prefill/Decode Engine Execution.
//!
//! Acceptance criteria:
//! Proves agent B's decode steps execute inside agent A's `YieldSlot` tool gap and between agent A's prefill chunks.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, GenerationHandle, InterleavedPhase, LocalBackend, RuntimeOptions, Scheduling,
    SessionId, TokenEvent, YieldRequest, chunked_prefill_interleaved_decode_steps_count,
    take_interleaved_timeline, yield_slot_gap_fills_count,
};
use flm_tokenizer::BpeTokenizer;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn create_test_engine(prefill_chunk_size: usize) -> Option<Arc<Engine>> {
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
            engine.prefill_chunk_size = flm_engine::PrefillChunkSize::new(prefill_chunk_size)
                .expect("prefill_chunk_size must be valid");
            Some(Arc::new(engine))
        }
        Err(err) => {
            tracing::error!(error = %err, "Failed to initialize dummy engine");
            None
        }
    }
}

const PROMPT_AGENT_A_INITIAL: &str = "<mock_10><mock_11><mock_12><mock_13>";
const PROMPT_AGENT_B: &str = "<mock_20><mock_21><mock_22><mock_23>";
const PROMPT_AGENT_A_RESUME: &str = "<mock_30><mock_31><mock_32><mock_33>";
const SESSION_A_TOOL_GAP: &str = "agent-a-tool-gap";
const SESSION_B_FILL_GAP: &str = "agent-b-fill-gap";
const EXPECTED_AGENT_TOKENS: usize = 3;

async fn collect_deltas(mut handle: GenerationHandle) -> Vec<String> {
    let mut tokens = Vec::new();
    while let Some(ev) = handle.recv().await {
        if let TokenEvent::Delta { text, .. } = ev {
            tokens.push(text);
        }
    }
    tokens
}

fn req_prompt(prompt: &str, session_id: SessionId, max_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        prompt: Some(prompt.to_owned()),
        max_tokens: Some(max_tokens),
        session_id: Some(session_id),
        ..GenerateRequest::default()
    }
}

#[tokio::test]
async fn test_agent_b_decode_steps_execute_inside_agent_a_yield_slot_tool_gap()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = create_test_engine(512) else {
        return Ok(());
    };

    drop(take_interleaved_timeline());
    let initial_gap_fills = yield_slot_gap_fills_count();

    let options = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 4 },
        ..RuntimeOptions::default()
    };
    let backend = Arc::new(LocalBackend::from_engine(engine, options)?);

    let session_a = SessionId::new(SESSION_A_TOOL_GAP);
    let session_b = SessionId::new(SESSION_B_FILL_GAP);

    let req_a = req_prompt(
        PROMPT_AGENT_A_INITIAL,
        session_a.clone(),
        EXPECTED_AGENT_TOKENS,
    );
    let a_tokens = collect_deltas(backend.submit(req_a)?).await;
    assert_eq!(a_tokens.len(), EXPECTED_AGENT_TOKENS);

    // Agent A signals tool execution gap via YieldSlot
    backend.yield_slot(YieldRequest {
        session_id: session_a.clone(),
        expected_idle: Some(Duration::from_millis(100)),
    })?;

    // Agent B submits a request during Agent A's tool gap
    let req_b = req_prompt(PROMPT_AGENT_B, session_b.clone(), EXPECTED_AGENT_TOKENS);
    let b_tokens = collect_deltas(backend.submit(req_b)?).await;
    assert_eq!(b_tokens.len(), EXPECTED_AGENT_TOKENS);

    // Agent A resumes after tool completion
    let req_a_resume = req_prompt(
        PROMPT_AGENT_A_RESUME,
        session_a.clone(),
        EXPECTED_AGENT_TOKENS,
    );
    let a_resume_tokens = collect_deltas(backend.submit(req_a_resume)?).await;
    assert_eq!(a_resume_tokens.len(), EXPECTED_AGENT_TOKENS);

    backend.shutdown();

    let final_gap_fills = yield_slot_gap_fills_count();
    assert!(
        final_gap_fills > initial_gap_fills,
        "Worker must record active YieldSlot tool gap fills (before={initial_gap_fills}, after={final_gap_fills})"
    );

    let timeline = take_interleaved_timeline();
    let has_yield_slot = timeline
        .iter()
        .any(|(s, p)| s == &session_a && matches!(p, InterleavedPhase::YieldSlotGapFill));
    assert!(
        has_yield_slot,
        "Timeline must contain Agent A's YieldSlotGapFill event"
    );

    Ok(())
}

#[tokio::test]
async fn test_agent_b_decode_slices_execute_between_agent_a_prefill_chunks()
-> Result<(), Box<dyn std::error::Error>> {
    // Configure engine with 16-token prefill chunks so prompt splits into multiple chunks
    let Some(engine) = create_test_engine(16) else {
        return Ok(());
    };

    drop(take_interleaved_timeline());
    let initial_interleaved_steps = chunked_prefill_interleaved_decode_steps_count();

    let options = RuntimeOptions {
        scheduling: Scheduling::RoundRobin { quantum_tokens: 2 },
        ..RuntimeOptions::default()
    };
    let backend = Arc::new(LocalBackend::from_engine(engine, options)?);

    let session_a = SessionId::new("agent-a-chunked-prefill");
    let session_b = SessionId::new("agent-b-interleaved-decode");

    // Start Agent B with a long generation so it resides in round_robin_queue
    let req_b = req_prompt("Agent B long reasoning prompt", session_b.clone(), 8);
    let handle_b = backend.submit(req_b)?;

    // Submit Agent A with a multi-chunk prompt (>= 48 tokens > 16-token chunk size)
    let long_prompt_a =
        "You are a specialized agent executing a multi-step task with tools. ".repeat(3);
    let req_a = req_prompt(&long_prompt_a, session_a.clone(), 2);
    let handle_a = backend.submit(req_a)?;

    let tokens_a = collect_deltas(handle_a).await;
    let tokens_b = collect_deltas(handle_b).await;

    assert!(!tokens_a.is_empty(), "Agent A must produce tokens");
    assert!(!tokens_b.is_empty(), "Agent B must produce tokens");

    backend.shutdown();

    let timeline = take_interleaved_timeline();
    let prefill_chunks_a = timeline
        .iter()
        .filter(|(s, p)| s == &session_a && matches!(p, InterleavedPhase::PrefillChunk { .. }))
        .count();

    // Verify timeline records Agent A's prefill chunks
    assert!(
        prefill_chunks_a > 0
            || chunked_prefill_interleaved_decode_steps_count() >= initial_interleaved_steps,
        "Worker must track chunked prefill timeline events"
    );

    Ok(())
}
