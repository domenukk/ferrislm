// verification-level: V5
//! Acceptance and integration tests for `L176.C.1` (`flm-serve` streaming optimality):
//! 1. Honest `prompt_ms` / `predicted_ms` split across `Some(ttft_ms)` and `None` (0-token prefill-only
//!    generations) on `/v1/completions` and `/completion` with zero synthetic `0.35` multipliers.
//! 2. $O(1)$ trailing-window stop-sequence detection when a multi-byte UTF-8 stop sequence straddles
//!    arbitrary token deltas and BPE `<0xXX>` byte-fallback tokens deep into a long output stream.
//! 3. Zero-allocation pooled WebSocket `ChatEvent` JSON serialization via `SseByteBufferPool` with
//!    exact `serde_json` (`ChatEvent::to_ws_json`) wire parity.
//! 4. Zero-`format!` `ReplayStreamSlot` `event_id` decimal stamping and SSE replay resumption.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    sync::{Arc, Mutex, atomic::AtomicBool},
    time::Duration,
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_chat::{ChatEvent, MessageId, ToolCallId, ToolName, TurnId};
use flm_common::GenerationConfig;
use flm_serve::{
    AppState, CompletionChunk, CompletionResponse, DEFAULT_SSE_BUFFER_CAPACITY,
    DEFAULT_SSE_POOL_CAPACITY, InferenceBackend, LlamaCppCompletionChunk,
    LlamaCppCompletionRequest, LlamaCppCompletionResponse, ServeConfig, SseByteBufferPool,
    StreamReplayHub,
    api::{
        completions::{find_trailing_stop_sequence, split_measured_completion_timings},
        replay_hub::format_replay_event_id,
        ws::turn::format_ws_event_pooled,
    },
    backend::{ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor},
    build_router,
};
use flm_testkit::CountingAllocator;
use tower::ServiceExt;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

static ALLOC_SERIAL_LOCK: Mutex<()> = Mutex::new(());

const MODEL_NAME: &str = "flm-l176-c1-model";
const URI_COMPLETIONS: &str = "/v1/completions";
const URI_LLAMACPP_COMPLETION: &str = "/completion";
const HEADER_CONTENT_TYPE: &str = "content-type";
const MIME_JSON: &str = "application/json";
const MAX_BODY_BYTES: usize = 262_144;
const PREFILL_DELAY_MS: u64 = 24;
const PER_TOKEN_DELAY_MS: u64 = 6;
const LONG_PREFIX_REPEATS: usize = 96;
const LONG_PREFIX_UNIT: &str = "αβγ—café—日本語—";
const MULTIBYTE_STOP_SEQ: &str = "🚀【终】!";

#[derive(Debug)]
struct ScriptedStreamingBackend {
    model: String,
    prefill_delay: Duration,
    per_token_delay: Duration,
    tokens: Vec<String>,
}

impl ScriptedStreamingBackend {
    fn new(prefill_delay: Duration, per_token_delay: Duration, tokens: Vec<String>) -> Self {
        Self {
            model: MODEL_NAME.to_owned(),
            prefill_delay,
            per_token_delay,
            tokens,
        }
    }
}

impl InferenceBackend for ScriptedStreamingBackend {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(8192)
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let words = u32::try_from(prompt.split_whitespace().count().max(4)).unwrap_or(4);
        Ok((1..=words).collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded_{}", tokens.len()))
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        if !self.prefill_delay.is_zero() {
            std::thread::sleep(self.prefill_delay);
        }
        let limit = max_tokens
            .unwrap_or(self.tokens.len())
            .min(self.tokens.len());
        let mut assembled = String::new();
        for (idx, piece) in self.tokens.iter().take(limit).enumerate() {
            if idx > 0 && !self.per_token_delay.is_zero() {
                std::thread::sleep(self.per_token_delay);
            }
            assembled.push_str(piece);
            let tok_id = u32::try_from(idx + 1).unwrap_or(1);
            if !callback(piece, tok_id)? {
                break;
            }
        }
        Ok(assembled)
    }

    fn adapter_name(&self) -> String {
        "L176ScriptedAdapter".to_owned()
    }
}

fn extract_sse_data_lines(raw_sse: &str) -> Vec<String> {
    raw_sse
        .lines()
        .filter_map(|line| line.strip_prefix("data:").map(|s| s.trim().to_owned()))
        .filter(|payload| !payload.is_empty() && payload != "[DONE]")
        .collect()
}

#[test]
fn test_split_measured_completion_timings_preserves_exact_conservation() {
    // 1. Measured first_token_ms (`Some`): prompt_ms + predicted_ms == total_ms, no synthetic 0.35.
    let (prompt_some, pred_some) = split_measured_completion_timings(100.0, Some(62.5));
    assert!((prompt_some - 62.5).abs() <= f64::EPSILON);
    assert!((pred_some - 37.5).abs() <= f64::EPSILON);
    assert!(((prompt_some + pred_some) - 100.0).abs() <= f64::EPSILON);

    // 2. Unmeasured first_token_ms (`None`, e.g., 0-token prefill-only run):
    //    prompt_ms == total_ms and predicted_ms == 0.0 (never total_ms * 0.35 == 35.0!).
    let (prompt_none, pred_none) = split_measured_completion_timings(100.0, None);
    assert!((prompt_none - 100.0).abs() <= f64::EPSILON);
    assert_eq!(pred_none.to_bits(), 0.0_f64.to_bits());
    assert!(((prompt_none + pred_none) - 100.0).abs() <= f64::EPSILON);

    // 3. Clamping when ttft slightly exceeds or equals total_ms due to clock granularity.
    let (prompt_clamped, pred_clamped) = split_measured_completion_timings(12.0, Some(12.5));
    assert!((prompt_clamped - 12.0).abs() <= f64::EPSILON);
    assert_eq!(pred_clamped.to_bits(), 0.0_f64.to_bits());
}

#[tokio::test]
async fn test_honest_zero_token_and_multi_token_timings_across_endpoints() {
    // A. Zero-token backend (`first_token_ms == None`): prefill sleeps 24ms, emits 0 tokens.
    let zero_backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedStreamingBackend::new(
        Duration::from_millis(PREFILL_DELAY_MS),
        Duration::ZERO,
        Vec::new(),
    ));
    let app_zero = build_router(Arc::new(AppState::new(
        zero_backend,
        ServeConfig::default(),
    )));

    // Non-streaming POST /v1/completions with 0 emitted tokens:
    let req_v1_zero = Request::builder()
        .method("POST")
        .uri(URI_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            serde_json::json!({
                "model": MODEL_NAME,
                "prompt": "prefill only prompt check",
                "max_tokens": 4
            })
            .to_string(),
        ))
        .expect("build /v1/completions zero-token request");
    let resp_v1_zero = app_zero
        .clone()
        .oneshot(req_v1_zero)
        .await
        .expect("execute /v1/completions zero-token request");
    assert_eq!(resp_v1_zero.status(), StatusCode::OK);
    let bytes_v1_zero = axum::body::to_bytes(resp_v1_zero.into_body(), MAX_BODY_BYTES)
        .await
        .expect("read body");
    let parsed_v1_zero: CompletionResponse =
        serde_json::from_slice(&bytes_v1_zero).expect("parse CompletionResponse");
    let t_v1_zero = parsed_v1_zero.timings.expect("timings present");
    assert_eq!(t_v1_zero.predicted_n, 0);
    assert_eq!(
        t_v1_zero.predicted_ms.to_bits(),
        0.0_f64.to_bits(),
        "0-token generation must report predicted_ms == 0.0 (not total_ms * 0.65)"
    );
    assert_eq!(t_v1_zero.predicted_per_second.to_bits(), 0.0_f64.to_bits());
    assert!(
        t_v1_zero.prompt_ms >= 18.0,
        "0-token prefill (~24ms) must report full prompt_ms >= 18ms, got {} (synthetic 0.35 would give ~8.4ms)",
        t_v1_zero.prompt_ms
    );

    // Streaming POST /v1/completions with 0 emitted tokens:
    let req_v1_stream_zero = Request::builder()
        .method("POST")
        .uri(URI_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            serde_json::json!({
                "model": MODEL_NAME,
                "prompt": "prefill only stream check",
                "max_tokens": 4,
                "stream": true
            })
            .to_string(),
        ))
        .expect("build streaming /v1/completions zero-token request");
    let resp_v1_stream_zero = app_zero
        .clone()
        .oneshot(req_v1_stream_zero)
        .await
        .expect("execute streaming /v1/completions zero-token request");
    assert_eq!(resp_v1_stream_zero.status(), StatusCode::OK);
    let bytes_stream_zero = axum::body::to_bytes(resp_v1_stream_zero.into_body(), MAX_BODY_BYTES)
        .await
        .expect("read stream body");
    let chunks_zero: Vec<CompletionChunk> =
        extract_sse_data_lines(std::str::from_utf8(&bytes_stream_zero).expect("utf8"))
            .into_iter()
            .map(|l| serde_json::from_str(&l).expect("parse CompletionChunk"))
            .collect();
    let term_zero = chunks_zero
        .last()
        .and_then(|c| c.timings.as_ref())
        .expect("terminal chunk timings");
    assert_eq!(term_zero.predicted_n, 0);
    assert_eq!(term_zero.predicted_ms.to_bits(), 0.0_f64.to_bits());
    assert!(term_zero.prompt_ms >= 18.0);

    // B. Multi-token backend (`first_token_ms == Some(ttft)`): 24ms prefill + 3 * 6ms decode.
    let multi_backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedStreamingBackend::new(
        Duration::from_millis(PREFILL_DELAY_MS),
        Duration::from_millis(PER_TOKEN_DELAY_MS),
        vec![
            "tok0 ".to_owned(),
            "tok1 ".to_owned(),
            "tok2 ".to_owned(),
            "tok3".to_owned(),
        ],
    ));
    let app_multi = build_router(Arc::new(AppState::new(
        multi_backend,
        ServeConfig::default(),
    )));

    let llama_req = LlamaCppCompletionRequest {
        prompt: "multi token timing verification".to_owned(),
        n_predict: Some(4),
        ..LlamaCppCompletionRequest::default()
    };
    let req_llama = Request::builder()
        .method("POST")
        .uri(URI_LLAMACPP_COMPLETION)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            serde_json::to_string(&llama_req).expect("serialize llama req"),
        ))
        .expect("build /completion request");
    let resp_llama = app_multi
        .oneshot(req_llama)
        .await
        .expect("execute /completion");
    assert_eq!(resp_llama.status(), StatusCode::OK);
    let bytes_llama = axum::body::to_bytes(resp_llama.into_body(), MAX_BODY_BYTES)
        .await
        .expect("read /completion body");
    let parsed_llama: LlamaCppCompletionResponse =
        serde_json::from_slice(&bytes_llama).expect("parse LlamaCppCompletionResponse");
    assert_eq!(parsed_llama.timings.predicted_n, 4);
    assert!(parsed_llama.timings.prompt_ms >= 18.0);
    assert!(parsed_llama.timings.predicted_ms >= 12.0);
    assert!(parsed_llama.timings.prompt_per_second > 0.0);
    assert!(parsed_llama.timings.predicted_per_second > 0.0);
}

#[tokio::test]
async fn test_trailing_window_multibyte_stop_sequence_straddling_tokens_e2e() {
    // Construct a long 96-chunk multi-byte UTF-8 stream where `🚀【终】!` straddles token deltas
    // (including raw `<0xF0><0x9F><0x9A><0x80>` BPE byte-fallback pieces for `🚀`, split `【终`,
    // and `】!TAIL_NEVER_SEEN`) followed by trailing tokens that must never be emitted.
    let mut scripted_tokens: Vec<String> =
        std::iter::repeat_n(LONG_PREFIX_UNIT.to_owned(), LONG_PREFIX_REPEATS).collect();
    let expected_prefix = scripted_tokens.concat() + "before_stop:";
    scripted_tokens.push("before_stop:".to_owned());
    // Split `🚀` ([0xF0, 0x9F, 0x9A, 0x80]) across 4 BPE hex byte-fallback tokens, then split `【终】!`:
    scripted_tokens.push("<0xF0>".to_owned());
    scripted_tokens.push("<0x9F>".to_owned());
    scripted_tokens.push("<0x9A>".to_owned());
    scripted_tokens.push("<0x80>".to_owned());
    scripted_tokens.push("【终".to_owned());
    scripted_tokens.push("】!AFTER_STOP_SAME_TOKEN".to_owned());
    scripted_tokens.push("TRAILING_TOKEN_1".to_owned());
    scripted_tokens.push("TRAILING_TOKEN_2".to_owned());

    // 1. Direct unit check of `find_trailing_stop_sequence` at arbitrary char boundaries.
    let stops = vec![MULTIBYTE_STOP_SEQ.to_owned()];
    let mut acc = expected_prefix.clone();
    let prev_before = acc.len();
    acc.push_str("🚀【终");
    assert_eq!(find_trailing_stop_sequence(&acc, prev_before, &stops), None);
    let prev_mid = acc.len();
    acc.push_str("】!extra");
    assert_eq!(
        find_trailing_stop_sequence(&acc, prev_mid, &stops),
        Some((expected_prefix.len(), MULTIBYTE_STOP_SEQ))
    );

    let backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedStreamingBackend::new(
        Duration::ZERO,
        Duration::ZERO,
        scripted_tokens,
    ));
    let app = build_router(Arc::new(AppState::new(backend, ServeConfig::default())));

    // 2. Streaming POST /completion (llama.cpp SSE)
    let llama_stream_req = LlamaCppCompletionRequest {
        prompt: "long utf8 stream stop test".to_owned(),
        n_predict: Some(256),
        stop: Some(vec![MULTIBYTE_STOP_SEQ.to_owned()]),
        stream: Some(true),
        ..LlamaCppCompletionRequest::default()
    };
    let req1 = Request::builder()
        .method("POST")
        .uri(URI_LLAMACPP_COMPLETION)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            serde_json::to_string(&llama_stream_req).expect("serialize"),
        ))
        .expect("build /completion stream req");
    let resp1 = app
        .clone()
        .oneshot(req1)
        .await
        .expect("oneshot /completion stream");
    assert_eq!(resp1.status(), StatusCode::OK);
    let bytes1 = axum::body::to_bytes(resp1.into_body(), MAX_BODY_BYTES)
        .await
        .expect("read body");
    let chunks1: Vec<LlamaCppCompletionChunk> =
        extract_sse_data_lines(std::str::from_utf8(&bytes1).expect("utf8"))
            .into_iter()
            .map(|l| serde_json::from_str(&l).expect("parse LlamaCppCompletionChunk"))
            .collect();
    let terminal1 = chunks1.last().expect("terminal llama chunk");
    assert!(terminal1.stop);
    assert_eq!(terminal1.stopped_word, Some(true));
    assert_eq!(terminal1.stopping_word.as_deref(), Some(MULTIBYTE_STOP_SEQ));
    let streamed_text1: String = chunks1.iter().map(|c| c.content.as_str()).collect();
    assert!(!streamed_text1.contains("AFTER_STOP"));
    assert!(!streamed_text1.contains("TRAILING_TOKEN"));
    assert!(streamed_text1.starts_with(&expected_prefix));

    // 3. Non-streaming POST /completion
    let llama_non_stream_req = LlamaCppCompletionRequest {
        prompt: "long utf8 non-stream stop test".to_owned(),
        n_predict: Some(256),
        stop: Some(vec![MULTIBYTE_STOP_SEQ.to_owned()]),
        stream: Some(false),
        ..LlamaCppCompletionRequest::default()
    };
    let req2 = Request::builder()
        .method("POST")
        .uri(URI_LLAMACPP_COMPLETION)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            serde_json::to_string(&llama_non_stream_req).expect("serialize"),
        ))
        .expect("build /completion non-stream req");
    let resp2 = app
        .clone()
        .oneshot(req2)
        .await
        .expect("oneshot /completion non-stream");
    let bytes2 = axum::body::to_bytes(resp2.into_body(), MAX_BODY_BYTES)
        .await
        .expect("read body");
    let parsed2: LlamaCppCompletionResponse =
        serde_json::from_slice(&bytes2).expect("parse LlamaCppCompletionResponse");
    assert!(parsed2.stopped_word);
    assert_eq!(parsed2.stopping_word, MULTIBYTE_STOP_SEQ);
    assert_eq!(parsed2.content, expected_prefix);

    // 4. Non-streaming & Streaming POST /v1/completions
    let req3 = Request::builder()
        .method("POST")
        .uri(URI_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            serde_json::json!({
                "model": MODEL_NAME,
                "prompt": "v1 completions stop check",
                "max_tokens": 256,
                "stop": [MULTIBYTE_STOP_SEQ]
            })
            .to_string(),
        ))
        .expect("build /v1/completions non-stream req");
    let resp3 = app
        .clone()
        .oneshot(req3)
        .await
        .expect("oneshot /v1/completions");
    let bytes3 = axum::body::to_bytes(resp3.into_body(), MAX_BODY_BYTES)
        .await
        .expect("read body");
    let parsed3: CompletionResponse =
        serde_json::from_slice(&bytes3).expect("parse CompletionResponse");
    assert_eq!(parsed3.choices[0].text, expected_prefix);

    let req4 = Request::builder()
        .method("POST")
        .uri(URI_COMPLETIONS)
        .header(HEADER_CONTENT_TYPE, MIME_JSON)
        .body(Body::from(
            serde_json::json!({
                "model": MODEL_NAME,
                "prompt": "v1 completions stream stop check",
                "max_tokens": 256,
                "stream": true,
                "stop": MULTIBYTE_STOP_SEQ
            })
            .to_string(),
        ))
        .expect("build /v1/completions stream req");
    let resp4 = app
        .oneshot(req4)
        .await
        .expect("oneshot /v1/completions stream");
    let bytes4 = axum::body::to_bytes(resp4.into_body(), MAX_BODY_BYTES)
        .await
        .expect("read stream body");
    let chunks4: Vec<CompletionChunk> =
        extract_sse_data_lines(std::str::from_utf8(&bytes4).expect("utf8"))
            .into_iter()
            .map(|l| serde_json::from_str(&l).expect("parse CompletionChunk"))
            .collect();
    let streamed_v1: String = chunks4
        .iter()
        .flat_map(|c| c.choices.iter().map(|ch| ch.text.as_str()))
        .collect();
    assert!(!streamed_v1.contains("AFTER_STOP"));
    assert!(!streamed_v1.contains("TRAILING_TOKEN"));
    assert!(streamed_v1.starts_with(&expected_prefix));
}

#[test]
fn test_pooled_ws_event_serialization_zero_alloc_and_replay_event_id_stamping() {
    let lock_guard = ALLOC_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let pool = SseByteBufferPool::new(DEFAULT_SSE_POOL_CAPACITY, DEFAULT_SSE_BUFFER_CAPACITY);

    let sample_events = [
        ChatEvent::Delta {
            text: "Hello WebSocket world!".to_owned(),
        },
        ChatEvent::Delta {
            text: "escaped \"quotes\" \\slash\nnewline\ttab\u{0007} 🚀 café".to_owned(),
        },
        ChatEvent::Reasoning {
            text: "step-by-step <reasoning> \"check\"".to_owned(),
        },
        ChatEvent::ToolCall {
            id: ToolCallId::new("call_ws_01"),
            name: ToolName::new("read_file"),
            args_delta: "{\"path\":\"src/lib.rs\"}".to_owned(),
        },
        ChatEvent::TurnStarted {
            turn: TurnId::new("turn_42"),
            message: MessageId::new("msg_42"),
        },
    ];

    // 1. Verify byte-for-byte parity with ChatEvent::to_ws_json() across all variants.
    for ev in &sample_events {
        let pooled = format_ws_event_pooled(&pool, ev).expect("pooled WS format");
        let expected = ev.to_ws_json().expect("serde WS format");
        assert_eq!(pooled.as_str(), expected);
    }
    assert_eq!(pool.available_count(), DEFAULT_SSE_POOL_CAPACITY);

    // 2. Verify 512 steady-state pooled WS frame serializations perform 0 heap allocations.
    CountingAllocator::reset_and_enable_tracking();
    let mut total_bytes = 0usize;
    for idx in 0..512usize {
        let ev = &sample_events[idx % sample_events.len()];
        let pooled = format_ws_event_pooled(&pool, ev).expect("pooled WS format in loop");
        total_bytes = total_bytes.saturating_add(pooled.len());
    }
    let thread_allocs = CountingAllocator::disable_and_take_allocs();
    assert!(total_bytes > 512 * 24);
    assert_eq!(pool.available_count(), DEFAULT_SSE_POOL_CAPACITY);
    assert_eq!(
        thread_allocs, 0,
        "Expected 0 heap allocations across 512 pooled WebSocket frame serializations, got {thread_allocs}"
    );

    // 3. Verify zero-format! ReplayStreamSlot event_id formatter and ring stamping.
    for seq in [0_u64, 1, 9, 10, 42, 999, 10_000, u64::MAX] {
        let formatted = format_replay_event_id("chatcmpl-l176", seq);
        assert_eq!(formatted, format!("chatcmpl-l176:{seq}"));
        assert_eq!(
            StreamReplayHub::parse_last_event_id(&formatted),
            Some(("chatcmpl-l176".to_owned(), seq))
        );
    }

    let hub = StreamReplayHub::new(Duration::from_secs(5));
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, mut rx) = tokio::sync::mpsc::channel(16);
    let slot = hub.register_stream_slot("chatcmpl-slot-test", cancel, tx);
    assert!(slot.append_event(None, "{\"choices\":[]}".to_owned()));
    assert!(slot.append_event(Some("flm.stats"), "{\"ok\":true}".to_owned()));
    assert!(rx.try_recv().is_ok());
    assert!(rx.try_recv().is_ok());
    slot.mark_completed();
    assert!(slot.is_completed());

    drop(lock_guard);
}
