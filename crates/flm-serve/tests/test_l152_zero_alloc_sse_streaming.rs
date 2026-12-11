// verification-level: V5
//! Acceptance tests for `L152.E.1`: Zero-Allocation SSE Byte Buffer & Channel Object Pooling in `flm-serve`.
//!
//! Verifies:
//! 1. Streaming 1,000 tokens through `format_sse_chat_delta_zero_alloc` (`data: {"choices":[{"delta":{"content":"..."}}]}\n\n`)
//!    after warmup performs 0 heap allocations.
//! 2. Streaming 1,000 tokens through `SseByteBuffer` / `format_sse_openai_chunk_zero_alloc` full `OpenAI` SSE framing
//!    after warmup performs 0 heap allocations and matches `serde_json` wire schema parity.
//! 3. Streaming 1,000 tokens through `SseByteBufferPool` / `PooledSseChunk` producer-consumer channel handoff
//!    and RAII drop recycling performs 0 heap allocations.
//! 4. End-to-end HTTP SSE streaming via `POST /v1/chat/completions` (`chat_stream::stream_chat_completion`)
//!    emits valid `ChatCompletionChunk` frames, usage chunk, and `[DONE]`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::VecDeque, sync::Arc};

use axum::{body::Body, http::Request};
use flm_serve::{
    AppState, ChatCompletionChunk, ChatCompletionChunkDeltaToolCall, ChunkChoice, ChunkDelta,
    DEFAULT_SSE_BUFFER_CAPACITY, DEFAULT_SSE_POOL_CAPACITY, FinishReason, FunctionCallDeltaPayload,
    InferenceBackend, PromptTokensDetails, ResponseTimings, Role, SSE_CHAT_DELTA_PREFIX,
    SSE_CHAT_DELTA_SUFFIX, SSE_FRAME_TRAILER, ServeConfig, SseByteBuffer, SseByteBufferPool,
    SseChunkMetadata, UsageInfo, build_router, format_sse_chat_delta_zero_alloc,
    format_sse_openai_chunk_zero_alloc, names,
};
use flm_testkit::{CountingAllocator, MockBackend};
use tower::ServiceExt;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const STREAM_TOKEN_COUNT: usize = 1_000;
const TEST_COMPLETION_ID: &str = "chatcmpl-l152-zero-alloc";
const TEST_CREATED_TS: u64 = 1_720_000_000;
const TEST_MODEL_ID: &str = "mock-model";
const TEST_TOOL_CALL_ID: &str = "call_l152_01";
const TEST_TOOL_NAME: &str = "read_file";
const TEST_TOOL_ARGS: &str = "{\"path\":\"/tmp/a.txt\"}";
const URI_CHAT_COMPLETIONS: &str = "/v1/chat/completions";
const HTTP_METHOD_POST: &str = "POST";
const HEADER_CONTENT_TYPE: &str = "content-type";
const MIME_JSON: &str = "application/json";
const MAX_HTTP_BODY_BYTES: usize = 65_536;
const E2E_STREAM_REQUEST_BODY: &str = r#"{"model":"mock-model","messages":[{"role":"user","content":"Stream zero alloc test"}],"stream":true,"stream_options":{"include_usage":true}}"#;
const DEFAULT_FALLBACK_TOKEN: &str = "Hello";
const FIELD_CHOICES: &str = "choices";
const FIELD_DELTA: &str = "delta";
const FIELD_CONTENT: &str = "content";

const TOKEN_VOCAB: [&str; 8] = [
    "Hello",
    " world",
    ", zero-alloc",
    " SSE",
    " \"quoted\"",
    " line\nbreak\ttab\\slash",
    " ctrl\u{0007}\u{001b}",
    " rocket 🚀 café",
];

const fn vocab_token(idx: usize) -> &'static str {
    match TOKEN_VOCAB.as_slice().split_first() {
        Some((&first, rest)) => {
            let rem = idx % TOKEN_VOCAB.len();
            if rem == 0 {
                first
            } else {
                let mut pos = 1usize;
                let mut slice = rest;
                while let Some((&head, tail)) = slice.split_first() {
                    if pos == rem {
                        return head;
                    }
                    pos += 1;
                    slice = tail;
                }
                first
            }
        }
        None => DEFAULT_FALLBACK_TOKEN,
    }
}

#[test]
fn test_1000_tokens_compact_sse_delta_zero_alloc() {
    // Warm up thread-local SSE buffer.
    let warmup_len = format_sse_chat_delta_zero_alloc(vocab_token(0), str::len);
    assert!(warmup_len > SSE_CHAT_DELTA_PREFIX.len() + SSE_CHAT_DELTA_SUFFIX.len());

    let mut total_bytes_emitted = 0usize;
    let mut frames_emitted = 0usize;

    CountingAllocator::reset_and_enable_tracking();
    for idx in 0..STREAM_TOKEN_COUNT {
        let token = vocab_token(idx);
        let frame_len = format_sse_chat_delta_zero_alloc(token, |frame| {
            assert!(frame.starts_with(SSE_CHAT_DELTA_PREFIX));
            assert!(frame.ends_with(SSE_CHAT_DELTA_SUFFIX));
            frame.len()
        });
        total_bytes_emitted = total_bytes_emitted.saturating_add(frame_len);
        frames_emitted = frames_emitted.saturating_add(1);
    }
    let allocs = CountingAllocator::disable_and_take_allocs();

    assert_eq!(frames_emitted, STREAM_TOKEN_COUNT);
    assert!(total_bytes_emitted > STREAM_TOKEN_COUNT * SSE_CHAT_DELTA_PREFIX.len());
    assert_eq!(
        allocs, 0,
        "format_sse_chat_delta_zero_alloc performed {allocs} heap allocations across {STREAM_TOKEN_COUNT} tokens"
    );

    // Verify JSON round-trip validity for every vocabulary entry (including escaped chars).
    for &token in &TOKEN_VOCAB {
        let owned_frame = format_sse_chat_delta_zero_alloc(token, str::to_owned);
        let json_part = owned_frame
            .strip_prefix(names::SSE_DATA_PREFIX)
            .and_then(|s| s.strip_suffix(SSE_FRAME_TRAILER))
            .expect("strip SSE framing");
        let parsed: serde_json::Value =
            serde_json::from_str(json_part).expect("parse compact SSE delta JSON");
        let extracted = parsed
            .get(FIELD_CHOICES)
            .and_then(|c| c.get(0))
            .and_then(|c0| c0.get(FIELD_DELTA))
            .and_then(|d| d.get(FIELD_CONTENT))
            .and_then(serde_json::Value::as_str)
            .expect("extract delta.content");
        assert_eq!(extracted, token);
    }
}

#[test]
fn test_1000_tokens_openai_chunk_sse_zero_alloc_and_serde_parity() {
    let meta = SseChunkMetadata::new(TEST_COMPLETION_ID, TEST_CREATED_TS, TEST_MODEL_ID);
    let mut buffer = SseByteBuffer::with_capacity(DEFAULT_SSE_BUFFER_CAPACITY);

    // Warm up both explicit SseByteBuffer and thread-local buffer.
    let warm_frame = buffer.format_openai_content_delta_sse(&meta, vocab_token(0));
    assert!(warm_frame.starts_with(names::SSE_DATA_PREFIX));
    assert!(warm_frame.ends_with(SSE_FRAME_TRAILER));
    let initial_capacity = buffer.capacity();

    let warm_delta = ChunkDelta {
        role: None,
        content: Some(vocab_token(0).to_owned()),
        reasoning_content: None,
        tool_calls: None,
        audio: None,
        images: None,
    };
    let tls_warm_len = format_sse_openai_chunk_zero_alloc(&meta, &warm_delta, None, str::len);
    assert!(tls_warm_len > 0);

    let mut total_bytes = 0usize;
    CountingAllocator::reset_and_enable_tracking();
    for idx in 0..STREAM_TOKEN_COUNT {
        let token = vocab_token(idx);
        let sse_frame = buffer.format_openai_content_delta_sse(&meta, token);
        assert!(sse_frame.starts_with(names::SSE_DATA_PREFIX));
        assert!(sse_frame.ends_with(SSE_FRAME_TRAILER));
        total_bytes = total_bytes.saturating_add(sse_frame.len());

        let tls_len = format_sse_openai_chunk_zero_alloc(&meta, &warm_delta, None, |frame| {
            assert!(frame.starts_with(names::SSE_DATA_PREFIX));
            frame.len()
        });
        total_bytes = total_bytes.saturating_add(tls_len);
    }
    let allocs = CountingAllocator::disable_and_take_allocs();

    assert_eq!(
        allocs, 0,
        "OpenAI SSE chunk serializer performed {allocs} heap allocations across {STREAM_TOKEN_COUNT} tokens"
    );
    assert_eq!(buffer.capacity(), initial_capacity);
    assert!(total_bytes > STREAM_TOKEN_COUNT * 64);

    // Verify exact wire parity with serde_json::to_string(&ChatCompletionChunk) across all chunk variants.
    for &token in &TOKEN_VOCAB {
        let zero_alloc_json = buffer
            .format_openai_content_delta_json(&meta, token)
            .to_owned();
        let expected_chunk = ChatCompletionChunk {
            id: TEST_COMPLETION_ID.to_owned(),
            object: names::OBJECT_CHAT_COMPLETION_CHUNK.to_owned(),
            created: TEST_CREATED_TS,
            model: TEST_MODEL_ID.to_owned(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: None,
                    content: Some(token.to_owned()),
                    reasoning_content: None,
                    tool_calls: None,
                    audio: None,
                    images: None,
                },
                finish_reason: None,
            }],
            usage: None,
            timings: None,
        };
        let serde_json_str =
            serde_json::to_string(&expected_chunk).expect("serialize expected chunk");
        assert_eq!(zero_alloc_json, serde_json_str);
    }

    // Verify tool call + role + finish_reason + timings parity.
    let timings = ResponseTimings::from_counts(4, 12, 12.5, 8, 25.0, 2, 1);
    let complex_delta = ChunkDelta {
        role: Some(Role::Assistant),
        content: None,
        reasoning_content: Some("thinking step".to_owned()),
        tool_calls: Some(vec![ChatCompletionChunkDeltaToolCall {
            index: 0,
            id: Some(TEST_TOOL_CALL_ID.to_owned()),
            tool_type: Some(names::TOOL_TYPE_FUNCTION.to_owned()),
            function: Some(FunctionCallDeltaPayload {
                name: Some(TEST_TOOL_NAME.to_owned()),
                arguments: Some(TEST_TOOL_ARGS.to_owned()),
            }),
        }]),
        audio: None,
        images: None,
    };
    let complex_json = buffer
        .format_openai_chunk_json(
            &meta,
            &complex_delta,
            Some(FinishReason::ToolCalls),
            Some(&timings),
        )
        .to_owned();
    let parsed_complex: ChatCompletionChunk =
        serde_json::from_str(&complex_json).expect("deserialize complex chunk JSON");
    assert_eq!(parsed_complex.id, TEST_COMPLETION_ID);
    assert_eq!(
        parsed_complex.choices.first().and_then(|c| c.finish_reason),
        Some(FinishReason::ToolCalls)
    );
    assert_eq!(parsed_complex.timings, Some(timings.clone()));

    // Verify usage chunk parity.
    let usage = UsageInfo {
        prompt_tokens: 16,
        completion_tokens: 8,
        total_tokens: 24,
        prompt_tokens_details: Some(PromptTokensDetails {
            cached_tokens: Some(4),
        }),
    };
    let usage_json = buffer
        .format_openai_usage_chunk_json(&meta, &usage, Some(&timings))
        .to_owned();
    let parsed_usage: ChatCompletionChunk =
        serde_json::from_str(&usage_json).expect("deserialize usage chunk JSON");
    assert!(parsed_usage.choices.is_empty());
    assert_eq!(parsed_usage.usage.expect("usage present").total_tokens, 24);
}

#[test]
fn test_1000_tokens_pooled_sse_chunk_channel_recycling_zero_alloc() {
    let meta = SseChunkMetadata::new(TEST_COMPLETION_ID, TEST_CREATED_TS, TEST_MODEL_ID);
    let pool = SseByteBufferPool::new(DEFAULT_SSE_POOL_CAPACITY, DEFAULT_SSE_BUFFER_CAPACITY);
    let mut channel_queue = VecDeque::with_capacity(DEFAULT_SSE_POOL_CAPACITY);

    // Warmup cycle.
    let warmup_chunk = pool.acquire_openai_content_sse(&meta, vocab_token(0));
    channel_queue.push_back(warmup_chunk);
    let popped_warmup = channel_queue.pop_front().expect("pop warmup chunk");
    assert!(popped_warmup.as_str().starts_with(names::SSE_DATA_PREFIX));
    drop(popped_warmup);
    assert_eq!(pool.available_count(), DEFAULT_SSE_POOL_CAPACITY);

    let mut consumed_count = 0usize;
    let mut consumed_bytes = 0usize;

    CountingAllocator::reset_and_enable_tracking();
    for idx in 0..STREAM_TOKEN_COUNT {
        let token = vocab_token(idx);
        let chunk = if idx % 2 == 0 {
            pool.acquire_openai_content_sse(&meta, token)
        } else {
            pool.acquire_chat_delta(token)
        };
        channel_queue.push_back(chunk);

        if let Some(received) = channel_queue.pop_front() {
            assert!(received.as_str().starts_with(names::SSE_DATA_PREFIX));
            assert!(received.as_str().ends_with(SSE_FRAME_TRAILER));
            consumed_bytes = consumed_bytes.saturating_add(received.len());
            consumed_count = consumed_count.saturating_add(1);
            // Dropping `received` recycles the buffer back to `pool` with 0 allocations.
        }
    }
    let allocs = CountingAllocator::disable_and_take_allocs();

    assert_eq!(consumed_count, STREAM_TOKEN_COUNT);
    assert!(consumed_bytes > STREAM_TOKEN_COUNT * 32);
    assert_eq!(pool.available_count(), DEFAULT_SSE_POOL_CAPACITY);
    assert_eq!(
        allocs, 0,
        "SseByteBufferPool + PooledSseChunk channel loop performed {allocs} heap allocations across {STREAM_TOKEN_COUNT} tokens"
    );
}

#[tokio::test]
async fn test_e2e_chat_stream_router_emits_valid_sse_chunks() {
    let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new(TEST_MODEL_ID));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(state);

    let req = Request::builder()
        .method(HTTP_METHOD_POST)
        .uri(URI_CHAT_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(E2E_STREAM_REQUEST_BODY))
        .expect("build streaming POST /v1/chat/completions request");

    let resp = app.oneshot(req).await.expect("execute oneshot SSE request");
    assert_eq!(resp.status(), http::StatusCode::OK);

    let body_bytes = axum::body::to_bytes(resp.into_body(), MAX_HTTP_BODY_BYTES)
        .await
        .expect("read SSE response body");
    let body_text = std::str::from_utf8(&body_bytes).expect("valid UTF-8 SSE body");

    let mut assembled_content = String::new();
    let mut saw_done = false;
    let mut saw_usage_chunk = false;
    let mut chunk_count = 0usize;

    for line in body_text.lines() {
        if let Some(payload) = line.strip_prefix(names::SSE_DATA_PREFIX) {
            if payload == names::SSE_DONE_PAYLOAD {
                saw_done = true;
                continue;
            }
            let chunk: ChatCompletionChunk =
                serde_json::from_str(payload).expect("parse SSE ChatCompletionChunk JSON");
            assert_eq!(chunk.object, names::OBJECT_CHAT_COMPLETION_CHUNK);
            assert_eq!(chunk.model, TEST_MODEL_ID);
            if chunk.choices.is_empty() {
                assert!(chunk.usage.is_some());
                saw_usage_chunk = true;
            } else if let Some(first_choice) = chunk.choices.first()
                && let Some(ref text) = first_choice.delta.content
            {
                assembled_content.push_str(text);
            }
            chunk_count = chunk_count.saturating_add(1);
        }
    }

    assert!(saw_done, "SSE stream must terminate with data: [DONE]");
    assert!(
        saw_usage_chunk,
        "SSE stream with include_usage must emit usage chunk"
    );
    assert!(
        chunk_count >= 3,
        "Expected at least 3 SSE chunks, got {chunk_count}"
    );
    assert!(
        !assembled_content.is_empty(),
        "Expected non-empty assembled content from SSE stream"
    );
}
