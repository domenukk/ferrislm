// verification-level: V5
//! Integration tests for `Track L174.D.1` Part A:
//! 1. Single-emit Ollama streaming `POST /api/chat` multi-chunk `<tool_call>` + trailing-window stop scan.
//! 2. `/v1/responses` strongly-typed JSON-escaped tool SSE + incremental UTF-8 + `TokenQuotaPolicy` (`403`/`429`).
//! 3. `WebhookHub::events_since` & `ChannelRouter::routed_turns_since` monotonic sequence cursors past `256` cap.
//!
//! Memory footprint: Peak RSS < 50 MB (in-process mock backend + oneshot router).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use flm_common::GenerationConfig;
use flm_config::{ChannelConfig, TelegramChannelConfig, WebhookAuthPolicy, WebhookEndpointConfig};
use flm_serve::{
    NamedApiKey, ServeConfig, TokenQuotaPolicy,
    api::webhooks::{MAX_RECORDED_WEBHOOK_EVENTS, WebhookHub, build_quarantined_webhook_envelope},
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    build_router,
    channels::{ChannelKind, ChannelRouter, InboundChannelMessage, MAX_RECORDED_ROUTED_TURNS},
    state::AppState,
};
use serde_json::{Value, json};
use tower::ServiceExt;

const MOCK_MODEL_NAME: &str = "l174-mock";
const FORBIDDEN_ONLY_MODEL: &str = "other-model-only";
const KEY_RESTRICTED_MODEL_SECRET: &str = "sk-flm-model-restricted-01";
const KEY_TIGHT_BUDGET_SECRET: &str = "sk-flm-tight-budget-02";
const KEY_METERED_SECRET: &str = "sk-flm-metered-ok-03";
const MAX_BODY_READ_BYTES: usize = 256 * 1024;
const TOTAL_TEST_EVENTS: usize = 300;

#[derive(Debug)]
struct L174PartAMockBackend;

impl InferenceBackend for L174PartAMockBackend {
    fn model_name(&self) -> &'static str {
        MOCK_MODEL_NAME
    }
    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }
    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }
    fn supports_reasoning(&self) -> bool {
        true
    }
    fn supports_tools(&self) -> bool {
        true
    }
    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }
    fn adapter_name(&self) -> String {
        "cpu_mock".to_owned()
    }
    fn is_mock_backend(&self) -> bool {
        true
    }
    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }
    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let count = u32::try_from(text.split_whitespace().count().max(1))
            .map_err(|e| format!("token count overflow: {e}"))?;
        Ok((0..count).collect())
    }
    fn decode(&self, ids: &[u32]) -> Result<String, String> {
        Ok(format!("tok_{}", ids.len()))
    }
    fn generate_stream(
        &self,
        prompt: &str,
        _cfg: Option<&GenerationConfig>,
        _max_new_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let chunks: &[&str] = if prompt.contains("TRIGGER_ESCAPED_TOOL") {
            &[
                "Rocket ",
                "<0xF0>",
                "<0x9F>",
                "<0x9A>",
                "<0x80>",
                " done.",
                "<tool_call>{\"name\":\"ns/slash:tool\",",
                "\"arguments\":{\"path\":\"a\\\\b\\\"c\"}}</tool_call>",
            ]
        } else if prompt.contains("TRIGGER_STOP_SCAN") {
            &["alpha ", "beta ", "STOP_MARK", " trailing_unreachable"]
        } else {
            &[
                "<tool_call>",
                "{\"name\":\"lookup_weather\",",
                "\"arguments\":{\"city\":",
                "\"Zurich\",\"unit\":",
                "\"celsius\"}}",
                "</tool_call>",
            ]
        };
        let mut full = String::new();
        for (idx, chunk) in chunks.iter().enumerate() {
            full.push_str(chunk);
            let tok_id = u32::try_from(idx).map_err(|e| format!("tok idx overflow: {e}"))?;
            if !callback(chunk, tok_id)? {
                break;
            }
        }
        Ok(full)
    }
}

fn build_test_state_with_keys(keys: Vec<NamedApiKey>) -> Arc<AppState> {
    let cfg = ServeConfig {
        named_api_keys: keys,
        ..ServeConfig::default()
    };
    Arc::new(AppState::new(Arc::new(L174PartAMockBackend), cfg))
}

async fn send_json_request(
    state: Arc<AppState>,
    path: &str,
    bearer: Option<&str>,
    payload: &Value,
) -> Result<(StatusCode, Vec<u8>), Box<dyn std::error::Error>> {
    let mut builder = Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(tok) = bearer {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let resp = build_router(state)
        .oneshot(builder.body(Body::from(payload.to_string()))?)
        .await?;
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), MAX_BODY_READ_BYTES).await?;
    Ok((status, bytes.to_vec()))
}

#[tokio::test]
async fn test_ollama_stream_emits_single_completed_tool_call_and_trailing_stop()
-> Result<(), Box<dyn std::error::Error>> {
    let state = build_test_state_with_keys(Vec::new());
    let payload = json!({
        "model": MOCK_MODEL_NAME,
        "stream": true,
        "messages": [{ "role": "user", "content": "Check Zurich weather" }],
        "tools": [{ "type": "function", "function": { "name": "lookup_weather", "parameters": { "type": "object" } } }]
    });
    let (status, raw_bytes) =
        send_json_request(Arc::clone(&state), "/api/chat", None, &payload).await?;
    assert_eq!(status, StatusCode::OK);
    let body_text = String::from_utf8(raw_bytes)?;

    let mut tool_chunks: Vec<Value> = Vec::new();
    for line in body_text.lines().filter(|l| !l.trim().is_empty()) {
        let parsed: Value = serde_json::from_str(line)?;
        if let Some(calls) = parsed["message"]["tool_calls"].as_array()
            && !calls.is_empty()
        {
            tool_chunks.push(parsed);
        }
    }
    assert_eq!(
        tool_chunks.len(),
        1,
        "Streaming Ollama /api/chat must emit strictly 1 completed tool_calls chunk: {body_text}"
    );
    let call = &tool_chunks[0]["message"]["tool_calls"][0]["function"];
    assert_eq!(call["name"], "lookup_weather");
    assert_eq!(call["arguments"]["city"], "Zurich");
    assert_eq!(call["arguments"]["unit"], "celsius");

    let stop_payload = json!({
        "model": MOCK_MODEL_NAME, "stream": false,
        "messages": [{ "role": "user", "content": "TRIGGER_STOP_SCAN" }],
        "options": { "stop": ["STOP_MARK"] }
    });
    let (stop_status, stop_bytes) =
        send_json_request(state, "/api/chat", None, &stop_payload).await?;
    assert_eq!(stop_status, StatusCode::OK);
    let stop_json: Value = serde_json::from_slice(&stop_bytes)?;
    assert_eq!(stop_json["message"]["content"], "alpha beta ");
    Ok(())
}

#[tokio::test]
async fn test_responses_escaped_tool_sse_and_incremental_utf8()
-> Result<(), Box<dyn std::error::Error>> {
    let state = build_test_state_with_keys(Vec::new());
    let sse_req = json!({
        "model": MOCK_MODEL_NAME, "stream": true,
        "input": "TRIGGER_ESCAPED_TOOL",
        "tools": [{ "type": "function", "name": "ns/slash:tool" }]
    });
    let (sse_status, sse_bytes) = send_json_request(state, "/v1/responses", None, &sse_req).await?;
    assert_eq!(sse_status, StatusCode::OK);
    let sse_text = String::from_utf8(sse_bytes)?;
    assert!(!sse_text.contains('\u{FFFD}'));
    assert!(sse_text.contains('🚀'));

    let (mut saw_added, mut saw_done) = (false, false);
    for line in sse_text.lines() {
        if let Some(data_str) = line.strip_prefix("data: ") {
            let ev: Value = serde_json::from_str(data_str)?;
            if ev["type"] == "response.output_item.added" && ev["item"]["type"] == "function_call" {
                assert_eq!(ev["item"]["name"], "ns/slash:tool");
                saw_added = true;
            }
            if ev["type"] == "response.function_call_arguments.done" {
                assert_eq!(ev["name"], "ns/slash:tool");
                let args_str = ev["arguments"]
                    .as_str()
                    .ok_or("missing arguments string in done event")?;
                let parsed_args: Value = serde_json::from_str(args_str)?;
                assert_eq!(parsed_args["path"], "a\\b\"c");
                saw_done = true;
            }
        }
    }
    assert!(saw_added && saw_done);
    Ok(())
}

#[tokio::test]
async fn test_token_quota_and_allowed_models_across_responses_and_ollama()
-> Result<(), Box<dyn std::error::Error>> {
    let key_restricted = NamedApiKey::new("restricted-client", KEY_RESTRICTED_MODEL_SECRET)?
        .with_quota(TokenQuotaPolicy {
            allowed_models: vec![FORBIDDEN_ONLY_MODEL.to_owned()],
            ..TokenQuotaPolicy::default()
        });
    let key_tight =
        NamedApiKey::new("tight-client", KEY_TIGHT_BUDGET_SECRET)?.with_quota(TokenQuotaPolicy {
            total_token_budget: Some(5),
            ..TokenQuotaPolicy::default()
        });
    let key_metered =
        NamedApiKey::new("metered-client", KEY_METERED_SECRET)?.with_quota(TokenQuotaPolicy {
            total_token_budget: Some(10_000),
            ..TokenQuotaPolicy::default()
        });
    let metered_probe = key_metered.clone();
    let state = build_test_state_with_keys(vec![key_restricted, key_tight, key_metered]);

    let (ns_status, _) = send_json_request(
        Arc::clone(&state),
        "/v1/responses",
        Some(KEY_METERED_SECRET),
        &json!({ "model": MOCK_MODEL_NAME, "input": "hello non stream", "max_output_tokens": 16 }),
    )
    .await?;
    assert_eq!(ns_status, StatusCode::OK);
    let after_resp = state
        .quota_tracker
        .usage_for_key(&metered_probe)
        .total_tokens_used;
    assert!(after_resp > 0);

    let (ol_status, _) = send_json_request(
        Arc::clone(&state),
        "/api/chat",
        Some(KEY_METERED_SECRET),
        &json!({ "model": MOCK_MODEL_NAME, "stream": false, "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await?;
    assert_eq!(ol_status, StatusCode::OK);
    assert!(
        state
            .quota_tracker
            .usage_for_key(&metered_probe)
            .total_tokens_used
            > after_resp
    );

    let cases = [
        (
            "/v1/responses",
            json!({ "model": MOCK_MODEL_NAME, "input": "q", "max_output_tokens": 32 }),
        ),
        (
            "/v1/responses/compact",
            json!({ "model": MOCK_MODEL_NAME, "input": "q", "max_output_tokens": 32 }),
        ),
        (
            "/api/chat",
            json!({ "model": MOCK_MODEL_NAME, "stream": false, "messages": [{ "role": "user", "content": "q" }] }),
        ),
    ];
    for (route, body) in &cases {
        let (code_403, _) = send_json_request(
            Arc::clone(&state),
            route,
            Some(KEY_RESTRICTED_MODEL_SECRET),
            body,
        )
        .await?;
        assert_eq!(code_403, StatusCode::FORBIDDEN, "expected 403 on {route}");
        let (code_budget, budget_bytes) = send_json_request(
            Arc::clone(&state),
            route,
            Some(KEY_TIGHT_BUDGET_SECRET),
            body,
        )
        .await?;
        let budget_body = String::from_utf8(budget_bytes)?;
        assert!(
            budget_body.contains("total_token_budget"),
            "expected quota budget error message on {route}: {budget_body}"
        );
        let expected_budget_status = if *route == "/api/chat" {
            // `ollama_flat_error_middleware` maps 429 RateLimited to 503 on `/api/*`.
            StatusCode::SERVICE_UNAVAILABLE
        } else {
            StatusCode::TOO_MANY_REQUESTS
        };
        assert_eq!(
            code_budget, expected_budget_status,
            "unexpected status on {route}"
        );
    }
    Ok(())
}

#[test]
fn test_webhook_hub_and_channel_router_monotonic_cursors_past_256_cap()
-> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(MAX_RECORDED_WEBHOOK_EVENTS, 256);
    assert_eq!(MAX_RECORDED_ROUTED_TURNS, 256);

    let hub = WebhookHub::new();
    let endpoint = WebhookEndpointConfig {
        enabled: true,
        target_conversation_id: "conv-webhook-l174".to_owned(),
        auth: Some(WebhookAuthPolicy::BearerToken {
            secret_key_name: "WH_SECRET".to_owned(),
        }),
        secret_key_name: String::new(),
        signature_header: String::new(),
        allowed_tools_override: None,
    };

    let (mut wh_cursor, mut observed_wh) = (0_u64, Vec::with_capacity(TOTAL_TEST_EVENTS));
    for seq_idx in 1..=TOTAL_TEST_EVENTS {
        let raw_payload = format!("{{\"seq\":{seq_idx}}}");
        let envelope = build_quarantined_webhook_envelope(
            &format!("hook_{seq_idx}"),
            &endpoint,
            raw_payload.as_bytes(),
        )
        .map_err(|status| format!("webhook build failed: {status}"))?;
        let recorded = hub.record_and_deliver(envelope, None);
        assert_eq!(recorded.hook_id, format!("hook_{seq_idx}"));

        let (next_cursor, batch) = hub.events_since(wh_cursor);
        assert_eq!(batch.len(), 1, "event #{seq_idx} froze at ring cap");
        let parsed_seq = batch[0].parsed_json["seq"].as_u64().ok_or("missing seq")?;
        observed_wh.push(usize::try_from(parsed_seq)?);
        wh_cursor = next_cursor;
    }
    assert_eq!(observed_wh, (1..=TOTAL_TEST_EVENTS).collect::<Vec<_>>());
    assert_eq!(hub.recorded_events().len(), MAX_RECORDED_WEBHOOK_EVENTS);
    let (idle_wh_seq, idle_wh_vec) = hub.events_since(wh_cursor);
    assert_eq!(idle_wh_seq, TOTAL_TEST_EVENTS as u64);
    assert!(idle_wh_vec.is_empty() && idle_wh_vec.capacity() == 0);

    let channel_router = ChannelRouter::from_config(ChannelConfig {
        telegram: TelegramChannelConfig {
            enabled: true,
            allowed_sender_ids: vec!["alice_tg".to_owned()],
            ..TelegramChannelConfig::default()
        },
        ..ChannelConfig::default()
    })?;
    let (mut rt_cursor, mut observed_turns) = (0_u64, 0_usize);
    for seq_idx in 1..=TOTAL_TEST_EVENTS {
        let accepted_turn = channel_router.route_inbound_message(&InboundChannelMessage {
            kind: ChannelKind::Telegram,
            sender_id: "alice_tg".to_owned(),
            external_chat_id: "chat_42".to_owned(),
            external_thread_id: None,
            text: format!("turn_{seq_idx}"),
            attachments: Vec::new(),
            timestamp_ms: seq_idx as u64,
        })?;
        assert!(
            accepted_turn
                .quarantined_text
                .contains(&format!("turn_{seq_idx}"))
        );
        let (next_cursor, turns) = channel_router.routed_turns_since(rt_cursor);
        assert_eq!(turns.len(), 1, "routed turn #{seq_idx} froze at ring cap");
        observed_turns += turns.len();
        rt_cursor = next_cursor;
    }
    assert_eq!(observed_turns, TOTAL_TEST_EVENTS);
    assert_eq!(
        channel_router.routed_turns().len(),
        MAX_RECORDED_ROUTED_TURNS
    );
    let (idle_rt_seq, idle_rt_vec) = channel_router.routed_turns_since(rt_cursor);
    assert_eq!(idle_rt_seq, TOTAL_TEST_EVENTS as u64);
    assert!(idle_rt_vec.is_empty() && idle_rt_vec.capacity() == 0);
    Ok(())
}
