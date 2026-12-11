// verification-level: V5
//! Integration tests for `L145.B.1`: Prometheus metrics, latency histograms, `llamacpp:*` series,
//! and `timings` / `timings_per_token` across `/completion`, `/v1/completions`, and `/v1/chat/completions`
//! (`docs/design/llama_cpp_parity_ecosystem.md` §7.2).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_common::GenerationConfig;
use flm_serve::{
    AppState, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, CompletionChunk,
    CompletionRequest, CompletionResponse, IncomingChatMessage, InferenceBackend,
    LlamaCppCompletionChunk, LlamaCppCompletionRequest, LlamaCppCompletionResponse,
    LlamaCppTimings, ServeConfig,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor},
    build_router,
    names::{DrafterKind, MetricName, MetricType},
};
use tower::ServiceExt;

#[derive(Debug)]
struct MetricsTimingsTestBackend {
    model: String,
    cached_prefix_tokens: AtomicUsize,
    queue_depth: AtomicUsize,
}

impl MetricsTimingsTestBackend {
    fn new(model: &str, cached_prefix: usize) -> Self {
        Self {
            model: model.to_owned(),
            cached_prefix_tokens: AtomicUsize::new(cached_prefix),
            queue_depth: AtomicUsize::new(0),
        }
    }

    fn set_cached_prefix_tokens(&self, cached: usize) {
        self.cached_prefix_tokens.store(cached, Ordering::SeqCst);
    }
}

impl InferenceBackend for MetricsTimingsTestBackend {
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
        Some(4096)
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let count = u32::try_from(prompt.split_whitespace().count().max(4)).unwrap_or(4);
        Ok((1..=count).collect())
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
        let pieces = ["Alpha ", "Beta ", "Gamma"];
        let limit = max_tokens.unwrap_or(pieces.len()).min(pieces.len());
        let mut out = String::new();
        for (idx, piece) in pieces.iter().take(limit).enumerate() {
            out.push_str(piece);
            let tok_id = u32::try_from(idx + 10).unwrap_or(10);
            let keep_going = callback(piece, tok_id)?;
            if !keep_going {
                break;
            }
        }
        Ok(out)
    }

    fn adapter_name(&self) -> String {
        "L145TestAdapter".to_owned()
    }

    fn last_cached_prefix_tokens(&self, _session_id: Option<&str>) -> Option<usize> {
        let n = self.cached_prefix_tokens.load(Ordering::SeqCst);
        (n > 0).then_some(n)
    }

    fn queue_depth(&self) -> usize {
        self.queue_depth.load(Ordering::SeqCst)
    }
}

#[derive(Debug, Default)]
struct ParsedPrometheusExposition {
    helps: BTreeMap<String, String>,
    types: BTreeMap<String, String>,
    samples: Vec<(String, Option<String>, f64)>,
}

impl ParsedPrometheusExposition {
    fn parse(body: &str) -> Result<Self, String> {
        let mut out = Self::default();
        for (line_idx, raw_line) in body.lines().enumerate() {
            let line_no = line_idx + 1;
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("# HELP ") {
                let (metric, help) = rest
                    .split_once(' ')
                    .ok_or_else(|| format!("line {line_no}: malformed # HELP line: {line}"))?;
                if metric.is_empty() || help.trim().is_empty() {
                    return Err(format!(
                        "line {line_no}: empty metric or help in # HELP: {line}"
                    ));
                }
                out.helps.insert(metric.to_owned(), help.to_owned());
                continue;
            }
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let (metric, mtype) = rest
                    .split_once(' ')
                    .ok_or_else(|| format!("line {line_no}: malformed # TYPE line: {line}"))?;
                if !matches!(mtype, "counter" | "gauge" | "histogram") {
                    return Err(format!(
                        "line {line_no}: unsupported Prometheus metric type '{mtype}'"
                    ));
                }
                out.types.insert(metric.to_owned(), mtype.to_owned());
                continue;
            }
            if line.starts_with('#') {
                return Err(format!(
                    "line {line_no}: unexpected comment directive: {line}"
                ));
            }
            let (series_and_labels, value_str) = line
                .rsplit_once(' ')
                .ok_or_else(|| format!("line {line_no}: malformed sample line: {line}"))?;
            let value = value_str.parse::<f64>().map_err(|err| {
                format!("line {line_no}: invalid float value '{value_str}': {err}")
            })?;
            if !value.is_finite() {
                return Err(format!("line {line_no}: non-finite sample value {value}"));
            }
            if let Some(open_brace) = series_and_labels.find('{') {
                if !series_and_labels.ends_with('}') {
                    return Err(format!(
                        "line {line_no}: unclosed label set in '{series_and_labels}'"
                    ));
                }
                let series = &series_and_labels[..open_brace];
                let labels = &series_and_labels[open_brace + 1..series_and_labels.len() - 1];
                out.samples
                    .push((series.to_owned(), Some(labels.to_owned()), value));
            } else {
                out.samples
                    .push((series_and_labels.to_owned(), None, value));
            }
        }
        Ok(out)
    }

    fn series_names(&self) -> BTreeSet<String> {
        self.samples.iter().map(|(s, _, _)| s.clone()).collect()
    }
}

fn verify_timings_invariant(
    timings: &LlamaCppTimings,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> Result<(), String> {
    if timings.prompt_n.saturating_add(timings.cache_n) != prompt_tokens {
        return Err(format!(
            "prompt_n ({}) + cache_n ({}) != usage.prompt_tokens ({prompt_tokens})",
            timings.prompt_n, timings.cache_n
        ));
    }
    if timings.predicted_n != completion_tokens {
        return Err(format!(
            "predicted_n ({}) != usage.completion_tokens ({completion_tokens})",
            timings.predicted_n
        ));
    }
    Ok(())
}

#[test]
fn test_metric_name_enum_and_gate_r_timings_invariant() {
    assert_eq!(MetricName::ALL.len(), 28);
    let upstream = MetricName::upstream_llamacpp_names();
    assert_eq!(upstream.len(), 16);

    for metric in MetricName::ALL {
        assert!(
            metric.flm_name().starts_with("flm_"),
            "canonical metric name must start with flm_: {}",
            metric.flm_name()
        );
        assert!(
            !metric.help().is_empty(),
            "metric help must not be empty for {metric:?}"
        );
        let type_str = metric.metric_type().as_str();
        assert!(matches!(type_str, "counter" | "gauge" | "histogram"));
    }

    assert_eq!(
        MetricName::TimeToFirstTokenSeconds.metric_type(),
        MetricType::Histogram
    );
    assert_eq!(
        MetricName::InterTokenLatencySeconds.metric_type(),
        MetricType::Histogram
    );
    assert_eq!(
        MetricName::QueueWaitSeconds.metric_type(),
        MetricType::Histogram
    );

    // Gate R: reporting cached tokens inside `prompt_n` (instead of subtracting `cache_n` from
    // `prompt_tokens`) MUST cause the sum assertion `prompt_n + cache_n == usage.prompt_tokens` to fail.
    let total_prompt_tokens = 12usize;
    let cached_tokens = 5usize;
    let valid_timings = LlamaCppTimings::from_counts(
        cached_tokens,
        total_prompt_tokens - cached_tokens,
        4.0,
        3,
        6.0,
        2,
        1,
    );
    verify_timings_invariant(&valid_timings, total_prompt_tokens, 3)
        .expect("valid timings with prompt_n = prompt_tokens - cache_n must pass invariant");

    let buggy_timings_with_cached_inside_prompt_n = LlamaCppTimings::from_counts(
        cached_tokens,
        total_prompt_tokens, // BUG: cached tokens still counted inside prompt_n
        4.0,
        3,
        6.0,
        2,
        1,
    );
    let err_msg = verify_timings_invariant(
        &buggy_timings_with_cached_inside_prompt_n,
        total_prompt_tokens,
        3,
    )
    .expect_err(
        "Gate R: reporting cached tokens inside prompt_n must fail the prompt_n + cache_n == usage.prompt_tokens invariant",
    );
    assert!(err_msg.contains("usage.prompt_tokens"));
}

#[tokio::test]
async fn test_prometheus_metrics_exposition_and_llamacpp_names_toggle() {
    let backend = Arc::new(MetricsTimingsTestBackend::new("flm-metrics-model", 4));
    let default_cfg = ServeConfig::from_toml_str("[serve.metrics]\nllamacpp_names = false\n")
        .expect("parse default metrics config");
    assert!(!default_cfg.metrics.llamacpp_names);

    let state_default = Arc::new(AppState::new(backend.clone(), default_cfg));
    state_default.record_speculative_draft(DrafterKind::Mtp, 6, 4);
    state_default.record_speculative_draft(DrafterKind::DraftModel, 4, 3);
    state_default.record_speculative_draft(DrafterKind::Ngram, 2, 1);
    let sample_timings = LlamaCppTimings::from_counts(4, 8, 12.5, 3, 9.0, 12, 8);
    state_default.record_turn_timings(&sample_timings, 0.004);

    let app_default = build_router(state_default);
    let req = Request::builder()
        .method("GET")
        .uri("/metrics")
        .body(Body::empty())
        .expect("build /metrics request");
    let resp = app_default.oneshot(req).await.expect("oneshot /metrics");
    assert_eq!(resp.status(), StatusCode::OK);
    let body_bytes = axum::body::to_bytes(resp.into_body(), 262_144)
        .await
        .expect("read /metrics body");
    let body_str = std::str::from_utf8(&body_bytes).expect("utf8 /metrics");

    let parsed_default =
        ParsedPrometheusExposition::parse(body_str).expect("parse Prometheus exposition");
    let default_series = parsed_default.series_names();

    for metric in MetricName::ALL {
        let canonical = metric.flm_name();
        assert!(
            parsed_default.helps.contains_key(canonical),
            "missing # HELP for {canonical}"
        );
        assert_eq!(
            parsed_default.types.get(canonical).map(String::as_str),
            Some(metric.metric_type().as_str()),
            "mismatched # TYPE for {canonical}"
        );
    }

    assert!(default_series.contains("flm_time_to_first_token_seconds_bucket"));
    assert!(default_series.contains("flm_time_to_first_token_seconds_sum"));
    assert!(default_series.contains("flm_time_to_first_token_seconds_count"));
    assert!(default_series.contains("flm_inter_token_latency_seconds_bucket"));
    assert!(default_series.contains("flm_queue_wait_seconds_bucket"));
    assert!(default_series.contains("flm_prompt_seconds_total"));
    assert!(default_series.contains("flm_tokens_predicted_seconds_total"));
    assert!(default_series.contains("flm_prompt_tokens_cached_total"));
    assert!(default_series.contains("flm_requests_deferred"));
    assert!(default_series.contains("flm_decode_calls_total"));
    assert!(default_series.contains("flm_busy_sessions_per_decode"));
    assert!(default_series.contains("flm_spec_decode_draft_tokens_total"));
    assert!(default_series.contains("flm_spec_decode_accepted_tokens_total"));

    for llamacpp_name in MetricName::upstream_llamacpp_names() {
        assert!(
            !parsed_default.types.contains_key(llamacpp_name),
            "llamacpp series {llamacpp_name} must not be emitted when llamacpp_names = false"
        );
    }

    // Enable [serve.metrics] llamacpp_names = true
    let enabled_cfg = ServeConfig::from_toml_str("[serve.metrics]\nllamacpp_names = true\n")
        .expect("parse llamacpp_names = true config");
    assert!(enabled_cfg.metrics.llamacpp_names);

    let state_enabled = Arc::new(AppState::new(backend, enabled_cfg));
    state_enabled.record_speculative_draft(DrafterKind::Mtp, 4, 3);
    state_enabled.record_turn_timings(&sample_timings, 0.002);

    let app_enabled = build_router(state_enabled);
    let req2 = Request::builder()
        .method("GET")
        .uri("/metrics")
        .body(Body::empty())
        .expect("build /metrics request");
    let resp2 = app_enabled.oneshot(req2).await.expect("oneshot /metrics");
    assert_eq!(resp2.status(), StatusCode::OK);
    let body_bytes2 = axum::body::to_bytes(resp2.into_body(), 262_144)
        .await
        .expect("read /metrics body");
    let body_str2 = std::str::from_utf8(&body_bytes2).expect("utf8 /metrics");

    let parsed_enabled = ParsedPrometheusExposition::parse(body_str2)
        .expect("parse Prometheus exposition with llamacpp:* series");
    let enabled_series = parsed_enabled.series_names();

    let expected_16 = [
        "llamacpp:prompt_tokens_total",
        "llamacpp:prompt_seconds_total",
        "llamacpp:tokens_predicted_total",
        "llamacpp:tokens_predicted_seconds_total",
        "llamacpp:prompt_tokens_seconds",
        "llamacpp:predicted_tokens_seconds",
        "llamacpp:prompt_tokens_cached_total",
        "llamacpp:requests_processing",
        "llamacpp:requests_deferred",
        "llamacpp:n_decode_total",
        "llamacpp:n_busy_slots_per_decode",
        "llamacpp:n_tokens_max",
        "llamacpp:spec_decode_num_draft_tokens_total",
        "llamacpp:spec_decode_num_accepted_tokens_total",
        "llamacpp:spec_decode_num_drafts_total",
        "llamacpp:spec_decode_num_accepted_tokens_per_pos_total",
    ];
    assert_eq!(expected_16.len(), 16);
    for series in expected_16 {
        assert!(
            parsed_enabled.helps.contains_key(series),
            "missing # HELP for upstream series {series}"
        );
        assert!(
            parsed_enabled.types.contains_key(series),
            "missing # TYPE for upstream series {series}"
        );
        assert!(
            enabled_series.contains(series),
            "missing sample for upstream series {series}"
        );
    }
}

#[tokio::test]
async fn test_non_stream_timings_across_all_three_endpoints_uncached_and_cached() {
    let backend = Arc::new(MetricsTimingsTestBackend::new("flm-timings-model", 0));
    let state = Arc::new(AppState::new(
        backend.clone(),
        ServeConfig::default().with_llamacpp_metric_names(true),
    ));
    state.record_speculative_draft(DrafterKind::Mtp, 4, 3);
    let app = build_router(state);

    // 1. Uncached + Cached POST /completion
    for cached in [0usize, 3usize] {
        backend.set_cached_prefix_tokens(cached);
        let req_payload = LlamaCppCompletionRequest {
            prompt: "one two three four five six".to_owned(),
            n_predict: Some(3),
            ..LlamaCppCompletionRequest::default()
        };
        let req = Request::builder()
            .method("POST")
            .uri("/completion")
            .header("content-type", "application/json")
            .header("x-flm-session", "sess-llamacpp")
            .body(Body::from(
                serde_json::to_string(&req_payload).expect("serialize /completion"),
            ))
            .expect("build /completion request");
        let resp = app.clone().oneshot(req).await.expect("oneshot /completion");
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 65536)
            .await
            .expect("read /completion body");
        let parsed: LlamaCppCompletionResponse =
            serde_json::from_slice(&bytes).expect("parse LlamaCppCompletionResponse");
        assert_eq!(parsed.timings.cache_n, cached);
        verify_timings_invariant(
            &parsed.timings,
            parsed.tokens_evaluated,
            parsed.tokens_predicted,
        )
        .expect("/completion timings invariant");
        assert_eq!(parsed.timings.draft_n, 4);
        assert_eq!(parsed.timings.draft_n_accepted, 3);
        assert!(parsed.timings.prompt_per_second > 0.0);
        assert!(parsed.timings.predicted_per_second > 0.0);
    }

    // 2. Uncached + Cached POST /v1/completions
    for cached in [0usize, 2usize] {
        backend.set_cached_prefix_tokens(cached);
        let req_payload = serde_json::json!({
            "model": "flm-timings-model",
            "prompt": "one two three four five",
            "max_tokens": 3
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .header("x-flm-session", "sess-v1-comp")
            .body(Body::from(req_payload.to_string()))
            .expect("build /v1/completions request");
        let resp = app
            .clone()
            .oneshot(req)
            .await
            .expect("oneshot /v1/completions");
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 65536)
            .await
            .expect("read /v1/completions body");
        let parsed: CompletionResponse =
            serde_json::from_slice(&bytes).expect("parse CompletionResponse");
        let timings = parsed
            .timings
            .as_ref()
            .expect("/v1/completions must include timings");
        assert_eq!(timings.cache_n, cached);
        verify_timings_invariant(
            timings,
            parsed.usage.prompt_tokens,
            parsed.usage.completion_tokens,
        )
        .expect("/v1/completions timings invariant");
    }

    // 3. Uncached + Cached POST /v1/chat/completions
    for cached in [0usize, 3usize] {
        backend.set_cached_prefix_tokens(cached);
        let req_payload = ChatCompletionRequest {
            model: Some("flm-timings-model".to_owned()),
            messages: vec![IncomingChatMessage::user("hello world from timings test")],
            max_tokens: Some(3),
            ..ChatCompletionRequest::default()
        };
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("x-flm-session", "sess-chat")
            .body(Body::from(
                serde_json::to_string(&req_payload).expect("serialize chat request"),
            ))
            .expect("build /v1/chat/completions request");
        let resp = app
            .clone()
            .oneshot(req)
            .await
            .expect("oneshot /v1/chat/completions");
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 65536)
            .await
            .expect("read /v1/chat/completions body");
        let parsed: ChatCompletionResponse =
            serde_json::from_slice(&bytes).expect("parse ChatCompletionResponse");
        let timings = parsed
            .timings
            .as_ref()
            .expect("/v1/chat/completions must include timings");
        assert_eq!(timings.cache_n, cached);
        verify_timings_invariant(
            timings,
            parsed.usage.prompt_tokens,
            parsed.usage.completion_tokens,
        )
        .expect("/v1/chat/completions timings invariant");
    }
}

fn extract_sse_data_lines(raw_sse: &str) -> Vec<String> {
    raw_sse
        .lines()
        .filter_map(|line| line.strip_prefix("data:").map(|s| s.trim().to_owned()))
        .filter(|payload| !payload.is_empty() && payload != "[DONE]")
        .collect()
}

#[tokio::test]
async fn test_streaming_timings_per_token_across_all_three_endpoints() {
    let backend = Arc::new(MetricsTimingsTestBackend::new("flm-stream-model", 2));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(state);

    // 1. Streaming /completion with timings_per_token: true
    let llama_req = LlamaCppCompletionRequest {
        prompt: "alpha beta gamma delta epsilon".to_owned(),
        n_predict: Some(3),
        stream: Some(true),
        timings_per_token: Some(true),
        ..LlamaCppCompletionRequest::default()
    };
    let req1 = Request::builder()
        .method("POST")
        .uri("/completion")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&llama_req).expect("serialize stream /completion"),
        ))
        .expect("build stream /completion");
    let resp1 = app
        .clone()
        .oneshot(req1)
        .await
        .expect("oneshot stream /completion");
    assert_eq!(resp1.status(), StatusCode::OK);
    let bytes1 = axum::body::to_bytes(resp1.into_body(), 65536)
        .await
        .expect("read stream /completion");
    let chunks1: Vec<LlamaCppCompletionChunk> =
        extract_sse_data_lines(std::str::from_utf8(&bytes1).expect("utf8"))
            .into_iter()
            .map(|line| serde_json::from_str(&line).expect("parse LlamaCppCompletionChunk"))
            .collect();
    assert!(
        chunks1.len() >= 2,
        "expected multiple chunks on /completion"
    );
    for chunk in &chunks1 {
        let t = chunk
            .timings
            .as_ref()
            .expect("every chunk on /completion with timings_per_token=true must carry timings");
        assert_eq!(t.cache_n, 2);
        assert!(t.prompt_n > 0);
    }

    // 2. Streaming /v1/completions with timings_per_token: true
    let comp_req: CompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "flm-stream-model",
        "prompt": "alpha beta gamma delta epsilon",
        "max_tokens": 3,
        "stream": true,
        "timings_per_token": true
    }))
    .expect("build CompletionRequest");
    let req2 = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&comp_req).expect("serialize stream /v1/completions"),
        ))
        .expect("build stream /v1/completions");
    let resp2 = app
        .clone()
        .oneshot(req2)
        .await
        .expect("oneshot stream /v1/completions");
    assert_eq!(resp2.status(), StatusCode::OK);
    let bytes2 = axum::body::to_bytes(resp2.into_body(), 65536)
        .await
        .expect("read stream /v1/completions");
    let chunks2: Vec<CompletionChunk> =
        extract_sse_data_lines(std::str::from_utf8(&bytes2).expect("utf8"))
            .into_iter()
            .map(|line| serde_json::from_str(&line).expect("parse CompletionChunk"))
            .collect();
    assert!(
        chunks2.len() >= 2,
        "expected multiple chunks on /v1/completions"
    );
    for chunk in &chunks2 {
        let t = chunk.timings.as_ref().expect(
            "every chunk on /v1/completions with timings_per_token=true must carry timings",
        );
        assert_eq!(t.cache_n, 2);
        assert!(t.prompt_n > 0);
    }

    // 3. Streaming /v1/chat/completions with timings_per_token: true
    let chat_req = ChatCompletionRequest {
        model: Some("flm-stream-model".to_owned()),
        messages: vec![IncomingChatMessage::user("alpha beta gamma delta epsilon")],
        max_tokens: Some(3),
        stream: Some(true),
        timings_per_token: Some(true),
        ..ChatCompletionRequest::default()
    };
    let req3 = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&chat_req).expect("serialize stream /v1/chat/completions"),
        ))
        .expect("build stream /v1/chat/completions");
    let resp3 = app
        .oneshot(req3)
        .await
        .expect("oneshot stream /v1/chat/completions");
    assert_eq!(resp3.status(), StatusCode::OK);
    let bytes3 = axum::body::to_bytes(resp3.into_body(), 65536)
        .await
        .expect("read stream /v1/chat/completions");
    let chunks3: Vec<ChatCompletionChunk> =
        extract_sse_data_lines(std::str::from_utf8(&bytes3).expect("utf8"))
            .into_iter()
            .map(|line| serde_json::from_str(&line).expect("parse ChatCompletionChunk"))
            .collect();
    assert!(
        chunks3.len() >= 2,
        "expected multiple chunks on /v1/chat/completions"
    );
    for chunk in &chunks3 {
        let t = chunk.timings.as_ref().expect(
            "every chunk on /v1/chat/completions with timings_per_token=true must carry timings",
        );
        assert_eq!(t.cache_n, 2);
        assert!(t.prompt_n > 0);
    }
}
