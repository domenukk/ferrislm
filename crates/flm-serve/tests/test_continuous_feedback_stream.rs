// verification-level: V5
//! Integration test for L76.F.4: Continuous Real-Time User Feedback Pipeline over SSE in `flm-serve`
//! (`crates/flm-serve/src/api/chat_stream.rs`).
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_runtime::{GenerateRequest, Runtime, RuntimeOptions, Scheduling, SessionExecutionMode};
use flm_serve::{AppState, InferenceBackend, ServeConfig, build_router};
use flm_testkit::{MockBackend, tiny_model::TinyModelSpec};
use futures::StreamExt;
use tower::ServiceExt;

const TEST_MODEL_ID: &str = "continuous-feedback-test-model";
const ENDPOINT_CHAT_COMPLETIONS: &str = "/v1/chat/completions";
const CONTENT_TYPE_JSON: &str = "application/json";
const REPEATED_PROMPT_WORD: &str = "alpha";
const PROMPT_WORD_COUNT: usize = 300;
const REQUEST_TIMEOUT: Duration = Duration::from_mins(2);
const BLOCKER_PROMPT_TOKENS: usize = 4;
const BLOCKER_MAX_TOKENS: usize = 1;

fn build_thinking_test_runtime(
    config_json: &str,
    options: RuntimeOptions,
) -> Result<Arc<Runtime>, Box<dyn std::error::Error>> {
    let context =
        flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Auto)?;
    let config = flm_model::ModelConfig::from_json_str(config_json)?;
    let mut vocab = flm_tokenizer::bpe_constants::dummy_tokens::build_mock_vocab();
    let filler_start = flm_tokenizer::bpe_constants::dummy_tokens::FILLER_FIRST_ID.get();
    let filler_end = flm_tokenizer::bpe_constants::dummy_tokens::END_OF_TEXT_ID.get();
    vocab.retain(|_, &mut id| {
        id != flm_tokenizer::bpe_constants::dummy_tokens::UNK_ID.get()
            && !(filler_start..filler_end).contains(&id)
    });
    for filler_id in filler_start..filler_end {
        vocab.insert(
            format!("<think>step_{filler_id}</think>ok_{filler_id}"),
            filler_id,
        );
    }
    vocab.insert(
        "<think>step</think>ok".to_owned(),
        flm_tokenizer::bpe_constants::dummy_tokens::UNK_ID.get(),
    );
    let tokenizer = Arc::new(
        flm_tokenizer::BpeTokenizer::from_vocab(
            vocab,
            Some(flm_tokenizer::bpe_constants::dummy_tokens::ROLE_END_ID.get()),
            Some(flm_tokenizer::bpe_constants::dummy_tokens::BOS_ID.get()),
        )
        .with_unk_token(flm_tokenizer::bpe_constants::dummy_tokens::UNK_ID)?,
    );
    let engine = Arc::new(flm_engine::Engine::with_dummy(context, &config, tokenizer)?);
    Ok(Arc::new(Runtime::new(engine, options)?))
}

#[tokio::test]
async fn test_continuous_feedback_stream() -> Result<(), Box<dyn std::error::Error>> {
    let rt_options = RuntimeOptions {
        max_sessions: None,
        max_active_prefill_slots: 1,
        max_queue_depth: 16,
        scheduling: Scheduling::Exclusive,
        stats_hz: 10,
        ..RuntimeOptions::default()
    };
    let spec = TinyModelSpec {
        num_layers: 1,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 2048,
    };
    let config_json = spec.config_json_string().replace(
        "\"max_position_embeddings\": 512",
        "\"max_position_embeddings\": 2048",
    );
    let runtime = build_thinking_test_runtime(&config_json, rt_options)?;

    // Hold the active worker slot with a brief blocker turn so the SSE request enters the queue first.
    let mut blocker_handle = runtime.submit(GenerateRequest {
        prompt_tokens: Some(vec![1u32; BLOCKER_PROMPT_TOKENS]),
        max_tokens: Some(BLOCKER_MAX_TOKENS),
        greedy: true,
        mode: SessionExecutionMode::Anonymous,
        ..GenerateRequest::default()
    })?;
    let drain_blocker = tokio::spawn(async move {
        while let Some(ev) = blocker_handle.recv().await {
            if matches!(
                ev,
                flm_runtime::TokenEvent::Done { .. } | flm_runtime::TokenEvent::Finished { .. }
            ) {
                break;
            }
        }
    });

    let mock_backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::with_responses(
        TEST_MODEL_ID,
        vec!["ok".to_owned()],
    ));
    let serve_config = ServeConfig {
        request_timeout: REQUEST_TIMEOUT,
        ..ServeConfig::default()
    };
    let state =
        Arc::new(AppState::new(mock_backend, serve_config).with_runtime(Arc::clone(&runtime)));
    let app = build_router(state);

    let long_content = vec![REPEATED_PROMPT_WORD; PROMPT_WORD_COUNT].join(" ");
    let payload = serde_json::json!({
        "model": TEST_MODEL_ID,
        "messages": [{"role": "user", "content": long_content}],
        "stream": true,
        "enable_thinking": true,
        "max_tokens": 6
    })
    .to_string();

    let req = Request::builder()
        .method("POST")
        .uri(ENDPOINT_CHAT_COMPLETIONS)
        .header("content-type", CONTENT_TYPE_JSON)
        .body(Body::from(payload))?;

    let resp = app.oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);

    let mut body_stream = resp.into_body().into_data_stream();
    let mut raw_sse = String::new();
    while let Ok(Some(chunk_res)) = tokio::time::timeout(REQUEST_TIMEOUT, body_stream.next()).await
    {
        let bytes = chunk_res?;
        raw_sse.push_str(std::str::from_utf8(&bytes)?);
        if raw_sse.contains("data: [DONE]") {
            break;
        }
    }

    drain_blocker.await?;

    // Parse all `data: ` JSON payloads in order.
    let mut event_types = Vec::new();
    let mut progress_counts = Vec::new();
    let mut saw_reasoning_delta = false;
    let mut saw_content_delta = false;
    let mut saw_stats_frame = false;
    let mut saw_done = false;

    for line in raw_sse.lines() {
        let trimmed = line.trim();
        let Some(data_str) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload_str = data_str.trim();
        if payload_str == "[DONE]" {
            saw_done = true;
            event_types.push("[DONE]".to_owned());
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(payload_str)?;
        if let Some(ev_type) = val.get("type").and_then(serde_json::Value::as_str) {
            event_types.push(ev_type.to_owned());
            if ev_type == "flm.prefill_progress" {
                let processed = val
                    .get("processed_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0);
                progress_counts.push(processed);
            } else if ev_type == "flm.stats" {
                saw_stats_frame = true;
            }
            continue;
        }
        if let Some(choice) = val
            .get("choices")
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.first())
            && let Some(delta) = choice.get("delta")
        {
            if let Some(r) = delta
                .get("reasoning_content")
                .and_then(serde_json::Value::as_str)
                && !r.is_empty()
            {
                saw_reasoning_delta = true;
                event_types.push("reasoning_content".to_owned());
            }
            if let Some(c) = delta.get("content").and_then(serde_json::Value::as_str)
                && !c.is_empty()
            {
                saw_content_delta = true;
                event_types.push("content".to_owned());
            }
        }
    }

    assert!(
        event_types.iter().any(|t| t == "flm.accepted"),
        "SSE stream must emit flm.accepted, got {event_types:?}"
    );
    assert!(
        event_types.iter().any(|t| t == "flm.prefill_started"),
        "SSE stream must emit flm.prefill_started, got {event_types:?}"
    );
    assert!(
        progress_counts.len() >= 2,
        "SSE stream must emit >= 2 flm.prefill_progress frames for multi-chunk prompt, got {progress_counts:?}"
    );
    assert!(
        event_types.iter().any(|t| t == "flm.prefilled"),
        "SSE stream must emit flm.prefilled, got {event_types:?}"
    );
    assert!(
        saw_reasoning_delta,
        "SSE stream must emit reasoning_content delta during <think> span, got {event_types:?}"
    );
    assert!(
        saw_content_delta,
        "SSE stream must emit visible content delta during decode, got {event_types:?}"
    );
    assert!(
        saw_stats_frame,
        "SSE stream must emit 10 Hz flm.stats frame, got {event_types:?}"
    );
    assert!(saw_done, "SSE stream must terminate with [DONE]");

    // Verify lifecycle ordering: flm.accepted -> flm.prefill_started -> flm.prefill_progress -> flm.prefilled -> reasoning_content -> content -> [DONE]
    let pos_accepted = event_types
        .iter()
        .position(|t| t == "flm.accepted")
        .ok_or("missing flm.accepted")?;
    let pos_started = event_types
        .iter()
        .position(|t| t == "flm.prefill_started")
        .ok_or("missing flm.prefill_started")?;
    let pos_progress = event_types
        .iter()
        .position(|t| t == "flm.prefill_progress")
        .ok_or("missing flm.prefill_progress")?;
    let pos_prefilled = event_types
        .iter()
        .position(|t| t == "flm.prefilled")
        .ok_or("missing flm.prefilled")?;
    let pos_reasoning = event_types
        .iter()
        .position(|t| t == "reasoning_content")
        .ok_or("missing reasoning_content")?;
    let pos_content = event_types
        .iter()
        .position(|t| t == "content")
        .ok_or("missing content")?;
    let pos_done = event_types
        .iter()
        .position(|t| t == "[DONE]")
        .ok_or("missing [DONE]")?;

    assert!(pos_accepted < pos_started);
    assert!(pos_started < pos_progress);
    assert!(pos_progress < pos_prefilled);
    assert!(pos_prefilled < pos_reasoning);
    assert!(pos_reasoning < pos_content);
    assert!(pos_content < pos_done);

    Ok(())
}
