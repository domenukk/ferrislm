// verification-level: V5
//! Gate R (Red-Before-Green) end-to-end verification suite.
//!
//! 1. Spec-exact `OpenAI` / `OpenAI`-reasoning (`o3`/`gpt-5`) / parallel `delta.tool_calls` ID preservation
//!    and clean non-XML `assistant` / `tool` wire payloads (`#[serde(deny_unknown_fields)]`).
//! 2. Spec-exact Anthropic `/v1/messages` Extended Thinking (`signature_delta` + `redacted_thinking`),
//!    adjacent same-role coalescing (`tool_result` blocks first), unsigned reasoning omission, and `HTTP 529` retry.
//! 3. Spec-exact Google Gemini `:streamGenerateContent` (`thoughtSignature` echo, no `thinkingBudget: 0`
//!    on `gemini-2.5-pro`, coalesced parallel `functionResponse`s, sanitized schemas, and `SdkRemoteBackend`
//!    sending ONLY `x-goog-api-key` without `Authorization: Bearer`).
//! 4. End-to-end real PNG + WAV + PDF multimodal delivery across `OpenAI`, Anthropic, and Gemini
//!    (`ChatApp` + `SdkRemoteBackend`) with clean MIME extraction.
//! 5. Mobile transport resilience: cross-completion `Last-Event-ID` mismatch / `HTTP 410` refusal,
//!    mid-line TCP `FIN` truncated JSON discard, streaming `Content-Encoding: gzip` SSE decoding,
//!    slow-uplink payload upload succeeding without premature chunk-idle abort, and immediate local
//!    failover on `HTTP 429 Retry-After: 120`.
#![forbid(unsafe_code)]
#![cfg(test)]

mod remote_protocols_gate_r_support;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::Body,
    http::{HeaderMap, StatusCode},
    response::Response,
    routing::post,
};
use base64::Engine as _;
use flm_agent::{
    ContentPart, GenerateRequest, InferenceBackend, Message, MessageId, MessageMeta, Role,
    TokenEvent, ToolCallId, ToolName, ToolSpec,
    sdk::{ModelSpec, SdkRemoteBackend},
};
use flm_chat::{
    ChatEvent, FinishReason, PresetId, UserInput,
    backend::{BackendRouter, BackendTarget, FailoverPolicy, MockBackend},
    remote_providers::{
        ANTHROPIC_API_KEY_HEADER, ApiProviderProtocol, build_anthropic_messages_body,
    },
    remote_transport::{HEADER_FLM_SESSION, RemoteHttpBackend, ReqwestTransport, RetryPolicy},
};
use remote_protocols_gate_r_support::{
    StrictOpenAiMessage, StrictOpenAiReasoningRequest, StrictOpenAiStandardRequest,
    make_probe_tool, open_chat_app_with_backend, spawn_axum_router,
    spawn_cross_completion_mismatch_server, spawn_gzip_sse_server,
    spawn_http_410_gone_resume_server, spawn_mid_line_fin_server, spawn_retry_after_120_server,
    spawn_slow_uplink_server,
};
use serde_json::{Value, json};

#[tokio::test]
async fn test_gate_r_openai_strict_schema_reasoning_models_and_parallel_native_tool_ids() {
    let captured_std: Arc<Mutex<Vec<(HeaderMap, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_std_clone = Arc::clone(&captured_std);

    let std_router = Router::new().route(
        "/v1/chat/completions",
        post(move |headers: HeaderMap, body: String| {
            let cap = Arc::clone(&captured_std_clone);
            async move {
                let step_idx = {
                    let mut guard = cap.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let idx = guard.len();
                    guard.push((headers, body.clone()));
                    idx
                };
                if let Err(err) = serde_json::from_str::<StrictOpenAiStandardRequest>(&body) {
                    let mut resp = Response::new(Body::from(format!(
                        r#"{{"error":{{"type":"invalid_request_error","message":"strict OpenAI schema rejected field: {err}"}}}}"#
                    )));
                    *resp.status_mut() = StatusCode::BAD_REQUEST;
                    return resp;
                }
                let sse = if step_idx == 0 {
                    concat!(
                        "data: {\"id\":\"chatcmpl-std1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"index\":0,\"id\":\"call_exact_alpha_01\",\"type\":\"function\",\"function\":{\"name\":\"probe_node\",\"arguments\":\"{\\\"node\\\":\\\"alpha\\\"}\"}},{\"index\":1,\"id\":\"call_exact_beta_02\",\"type\":\"function\",\"function\":{\"name\":\"probe_node\",\"arguments\":\"{\\\"node\\\":\\\"beta\\\"}\"}}]},\"finish_reason\":null}]}\r\n\r\n",
                        "data: {\"id\":\"chatcmpl-std1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\r\n\r\n",
                        "data: [DONE]\r\n\r\n"
                    )
                } else {
                    concat!(
                        "data: {\"id\":\"chatcmpl-std2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Both alpha and beta are healthy.\"},\"finish_reason\":\"stop\"}]}\r\n\r\n",
                        "data: [DONE]\r\n\r\n"
                    )
                };
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from(sse))
                    .expect("valid SSE response")
            }
        }),
    );

    let (std_addr, std_srv) = spawn_axum_router(std_router).await;
    let std_backend = Arc::new(
        RemoteHttpBackend::new(
            format!("http://{std_addr}/v1/chat/completions"),
            "gpt-4o",
            Arc::new(ReqwestTransport::new()),
        )
        .with_api_key("sk-openai-strict-test")
        .with_protocol(ApiProviderProtocol::OpenAiCompatible),
    );
    let tmp_std = tempfile::tempdir().expect("tempdir");
    let app_std = open_chat_app_with_backend(tmp_std.path(), std_backend, "gpt-4o").await;
    app_std
        .register_tool(make_probe_tool())
        .expect("register probe_node");

    let conv_id = app_std
        .create(PresetId::assistant())
        .await
        .expect("create conv");
    let mut stream = app_std
        .send(conv_id, UserInput::text("Probe alpha and beta in parallel"))
        .await
        .expect("send turn");

    let mut final_text = String::new();
    let mut done_reason = None;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text } => final_text.push_str(&text),
            ChatEvent::Done { reason, .. } => {
                done_reason = Some(reason);
                break;
            }
            ChatEvent::Error(err) => panic!("OpenAI strict 2-step turn failed: {err:?}"),
            _ => {}
        }
    }
    assert_eq!(done_reason, Some(FinishReason::Stop));
    assert_eq!(final_text, "Both alpha and beta are healthy.");

    let recorded = captured_std
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(recorded.len(), 2, "must execute 2 OpenAI steps");
    for (hdrs, _) in &recorded {
        assert!(
            !hdrs.contains_key(HEADER_FLM_SESSION),
            "3rd-party OpenAI request must NOT send custom x-flm-session CORS-breaking header"
        );
    }
    let step2_parsed: StrictOpenAiStandardRequest =
        serde_json::from_str(&recorded[1].1).expect("Step 2 must match strict OpenAI schema");
    let asst_msg = step2_parsed
        .messages
        .iter()
        .find(|m| m.role == "assistant")
        .expect("assistant tool_calls message present on Step 2");
    assert!(
        asst_msg.content.is_none(),
        "assistant.content must be null/omitted when only structured tool_calls were emitted, got: {:?}",
        asst_msg.content
    );
    assert_eq!(asst_msg.tool_calls.len(), 2);
    assert_eq!(asst_msg.tool_calls[0].id, "call_exact_alpha_01");
    assert_eq!(asst_msg.tool_calls[1].id, "call_exact_beta_02");

    let tool_msgs: Vec<&StrictOpenAiMessage> = step2_parsed
        .messages
        .iter()
        .filter(|m| m.role == "tool")
        .collect();
    assert_eq!(tool_msgs.len(), 2);
    assert_eq!(
        tool_msgs[0].tool_call_id.as_deref(),
        Some("call_exact_alpha_01")
    );
    assert_eq!(
        tool_msgs[1].tool_call_id.as_deref(),
        Some("call_exact_beta_02")
    );
    for tm in &tool_msgs {
        let content_str = tm
            .content
            .as_ref()
            .and_then(Value::as_str)
            .expect("tool content string");
        assert!(
            !content_str.contains("<tool_response>"),
            "OpenAI role=tool message must contain raw output without <tool_response> XML wrapper: {content_str}"
        );
    }
    std_srv.abort();

    for reasoning_model in ["o3-mini", "gpt-5"] {
        let (_, http_req) = flm_chat::remote_providers::build_provider_http_request(
            ApiProviderProtocol::OpenAiCompatible,
            "https://api.openai.com/v1/chat/completions",
            reasoning_model,
            Some("sk-reasoning-test"),
            &GenerateRequest {
                messages: vec![Message::user("Solve invariant")],
                max_tokens: Some(flm_agent::TokenCount::new(2048)),
                temperature: 0.7,
                top_p: 0.9,
                enable_thinking: Some(true),
                tools: vec![make_probe_tool().spec().clone()],
                ..GenerateRequest::default()
            },
        )
        .expect("build reasoning request");
        let parsed_reasoning: StrictOpenAiReasoningRequest =
            serde_json::from_str(&http_req.body_json).unwrap_or_else(|err| {
                panic!(
                    "reasoning model {reasoning_model} emitted forbidden fields ({err}): {}",
                    http_req.body_json
                )
            });
        assert_eq!(parsed_reasoning.model, reasoning_model);
        assert_eq!(parsed_reasoning.max_completion_tokens, Some(2048));
    }
}

fn assert_anthropic_unsigned_omission_and_coalescing() {
    let unsigned_req = GenerateRequest {
        messages: vec![
            Message::user("Initial prompt"),
            Message {
                id: MessageId::new("msg_unsigned_asst"),
                role: Role::Assistant,
                content: vec![
                    ContentPart::Reasoning("unsigned local thought".to_owned()),
                    ContentPart::ToolCall {
                        id: ToolCallId::new("toolu_u1"),
                        name: "probe_node".to_owned(),
                        arguments: r#"{"node":"n1"}"#.to_owned(),
                    },
                    ContentPart::ToolCall {
                        id: ToolCallId::new("toolu_u2"),
                        name: "probe_node".to_owned(),
                        arguments: r#"{"node":"n2"}"#.to_owned(),
                    },
                ],
                meta: MessageMeta::default(),
            },
            Message::user("<user_steer>Prioritize latency</user_steer>"),
            Message {
                id: MessageId::new("msg_tool_1"),
                role: Role::Tool,
                content: vec![ContentPart::ToolResult {
                    id: ToolCallId::new("toolu_u1"),
                    output: "ok1".to_owned(),
                    is_error: false,
                }],
                meta: MessageMeta::default(),
            },
            Message {
                id: MessageId::new("msg_tool_2"),
                role: Role::Tool,
                content: vec![ContentPart::ToolResult {
                    id: ToolCallId::new("toolu_u2"),
                    output: "ok2".to_owned(),
                    is_error: false,
                }],
                meta: MessageMeta::default(),
            },
        ],
        enable_thinking: Some(true),
        ..GenerateRequest::default()
    };
    let unsigned_body_str =
        build_anthropic_messages_body("claude-sonnet-4-5", &unsigned_req).expect("anthropic body");
    let unsigned_body: Value = serde_json::from_str(&unsigned_body_str).expect("valid json");
    let asst_blocks = unsigned_body["messages"][1]["content"]
        .as_array()
        .expect("assistant blocks");
    assert!(
        !asst_blocks.iter().any(|b| b["type"] == "thinking"),
        "unsigned Reasoning block without signature MUST be omitted: {asst_blocks:?}"
    );
    let msgs_arr = unsigned_body["messages"]
        .as_array()
        .expect("messages array");
    assert_eq!(
        msgs_arr.len(),
        3,
        "adjacent User steer + 2 Tool messages must coalesce into 1 user turn: {msgs_arr:?}"
    );
    let merged_user_blocks = msgs_arr[2]["content"]
        .as_array()
        .expect("merged user blocks");
    assert_eq!(merged_user_blocks.len(), 3);
    assert_eq!(merged_user_blocks[0]["type"], "tool_result");
    assert_eq!(merged_user_blocks[0]["tool_use_id"], "toolu_u1");
    assert_eq!(merged_user_blocks[1]["type"], "tool_result");
    assert_eq!(merged_user_blocks[1]["tool_use_id"], "toolu_u2");
    assert_eq!(merged_user_blocks[2]["type"], "text");
}

#[tokio::test]
async fn test_gate_r_anthropic_extended_thinking_signature_redacted_coalescing_and_529() {
    assert_anthropic_unsigned_omission_and_coalescing();

    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_clone = Arc::clone(&attempts);
    let step_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let step_bodies_clone = Arc::clone(&step_bodies);

    let anth_router = Router::new().route(
        "/v1/messages",
        post(move |headers: HeaderMap, body: String| {
            let counter = Arc::clone(&attempts_clone);
            let bodies = Arc::clone(&step_bodies_clone);
            async move {
                assert!(headers.get(ANTHROPIC_API_KEY_HEADER).is_some());
                assert!(
                    !headers.contains_key(HEADER_FLM_SESSION),
                    "Anthropic request must NOT carry x-flm-session"
                );
                let call_idx = counter.fetch_add(1, Ordering::SeqCst);
                if call_idx == 0 {
                    let mut resp = Response::new(Body::from(
                        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
                    ));
                    *resp.status_mut() = StatusCode::from_u16(529).expect("529 status");
                    return resp;
                }
                let parsed: Value = serde_json::from_str(&body).expect("valid Anthropic JSON");
                bodies
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(parsed);

                let sse = if call_idx == 1 {
                    concat!(
                        "event: message_start\r\n",
                        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_01\",\"role\":\"assistant\"}}\r\n\r\n",
                        "event: content_block_start\r\n",
                        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\r\n\r\n",
                        "event: content_block_delta\r\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Analyzing node alpha.\"}}\r\n\r\n",
                        "event: content_block_delta\r\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"EqQBCgIYAhIM_valid_sig_step1\"}}\r\n\r\n",
                        "event: content_block_stop\r\n",
                        "data: {\"type\":\"content_block_stop\",\"index\":0}\r\n\r\n",
                        "event: content_block_start\r\n",
                        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"redacted_thinking\",\"data\":\"EmwKAhgB_redacted_payload\"}}\r\n\r\n",
                        "event: content_block_stop\r\n",
                        "data: {\"type\":\"content_block_stop\",\"index\":1}\r\n\r\n",
                        "event: content_block_start\r\n",
                        "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_live_01\",\"name\":\"probe_node\",\"input\":{}}}\r\n\r\n",
                        "event: content_block_delta\r\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"node\\\":\\\"alpha\\\"}\"}}\r\n\r\n",
                        "event: message_delta\r\n",
                        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\r\n\r\n",
                        "event: message_stop\r\n",
                        "data: {\"type\":\"message_stop\"}\r\n\r\n"
                    )
                } else {
                    concat!(
                        "event: content_block_delta\r\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Claude verified alpha with signed thinking.\"}}\r\n\r\n",
                        "event: message_stop\r\n",
                        "data: {\"type\":\"message_stop\"}\r\n\r\n"
                    )
                };
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from(sse))
                    .expect("valid SSE response")
            }
        }),
    );

    let (addr, srv) = spawn_axum_router(anth_router).await;
    let anth_backend = Arc::new(
        RemoteHttpBackend::new(
            format!("http://{addr}/v1/messages"),
            "claude-sonnet-4-5",
            Arc::new(ReqwestTransport::new()),
        )
        .with_api_key("sk-ant-gate-r")
        .with_protocol(ApiProviderProtocol::AnthropicMessages)
        .with_retry_policy(RetryPolicy {
            base_delay_ms: 10,
            max_single_delay_ms: 30,
            max_retry_duration_ms: 3_000,
            max_attempts: 4,
            stream_chunk_idle_timeout_ms: 2_000,
        }),
    );

    let tmp_dir = tempfile::tempdir().expect("tempdir");
    let chat_app =
        open_chat_app_with_backend(tmp_dir.path(), anth_backend, "claude-sonnet-4-5").await;
    chat_app
        .register_tool(make_probe_tool())
        .expect("register probe_node");
    let conv = chat_app
        .create(PresetId::assistant())
        .await
        .expect("create");
    let mut input = UserInput::text("Why should we inspect node alpha? Prove step by step.");
    input.enable_thinking = Some(true);
    let mut stream = chat_app.send(conv, input).await.expect("send");

    let mut reply = String::new();
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text } => reply.push_str(&text),
            ChatEvent::Done { .. } => break,
            ChatEvent::Error(err) => panic!("Anthropic 2-step turn failed: {err:?}"),
            _ => {}
        }
    }
    assert_eq!(reply, "Claude verified alpha with signed thinking.");
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        3,
        "1x HTTP 529 retry + Step 1 + Step 2 = 3 calls"
    );

    let bodies = step_bodies
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(bodies.len(), 2);
    let step2 = &bodies[1];
    assert_eq!(
        step2["thinking"]["type"], "enabled",
        "Step 2 must keep thinking enabled across tool continuation"
    );
    assert!(
        step2.get("stop_sequences").is_none(),
        "Anthropic request must NOT inject </tool_call> stop_sequences"
    );
    let step2_asst = &step2["messages"][1]["content"];
    assert_eq!(step2_asst[0]["type"], "thinking");
    assert_eq!(step2_asst[0]["thinking"], "Analyzing node alpha.");
    assert_eq!(step2_asst[0]["signature"], "EqQBCgIYAhIM_valid_sig_step1");
    assert_eq!(step2_asst[1]["type"], "redacted_thinking");
    assert_eq!(step2_asst[1]["data"], "EmwKAhgB_redacted_payload");
    assert_eq!(step2_asst[2]["type"], "tool_use");
    assert_eq!(step2_asst[2]["id"], "toolu_live_01");
    assert_eq!(
        step2["messages"][2]["content"][0]["tool_use_id"],
        "toolu_live_01"
    );

    srv.abort();
}

#[tokio::test]
async fn test_gate_r_gemini_thought_signature_pro_budget_coalesced_responses_and_sdk_auth() {
    let gem_bodies: Arc<Mutex<Vec<(HeaderMap, Value)>>> = Arc::new(Mutex::new(Vec::new()));
    let gem_bodies_clone = Arc::clone(&gem_bodies);

    let gem_router = Router::new().route(
        "/v1beta/models/{*model_and_action}",
        post(move |headers: HeaderMap, body: String| {
            let store = Arc::clone(&gem_bodies_clone);
            async move {
                let parsed: Value = serde_json::from_str(&body).expect("valid Gemini JSON");
                let idx = {
                    let mut guard = store
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let i = guard.len();
                    guard.push((headers, parsed));
                    i
                };
                let sse = if idx == 0 {
                    concat!(
                        "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"Checking both nodes.\",\"thoughtSignature\":\"gem_sig_thought_01\"},{\"functionCall\":{\"name\":\"probe_node\",\"args\":{\"node\":\"alpha\"}},\"thoughtSignature\":\"gem_sig_fc_01\"},{\"functionCall\":{\"name\":\"probe_node\",\"args\":{\"node\":\"beta\"}},\"thoughtSignature\":\"gem_sig_fc_02\"}]}}]}\r\n\r\n",
                        "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[]},\"finishReason\":\"STOP\"}]}\r\n\r\n"
                    )
                } else {
                    "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Gemini verified both nodes.\"}]},\"finishReason\":\"STOP\"}]}\r\n\r\n"
                };
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from(sse))
                    .expect("valid Gemini SSE")
            }
        }),
    );

    let (addr, srv) = spawn_axum_router(gem_router).await;
    let gem_backend = Arc::new(
        RemoteHttpBackend::new(
            format!("http://{addr}/v1beta"),
            "gemini-2.5-pro",
            Arc::new(ReqwestTransport::new()),
        )
        .with_api_key("AIzaGeminiGateRKey")
        .with_protocol(ApiProviderProtocol::GeminiNative),
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let chat_app = open_chat_app_with_backend(tmp.path(), gem_backend, "gemini-2.5-pro").await;
    chat_app
        .register_tool(make_probe_tool())
        .expect("register probe_node");

    let conv = chat_app
        .create(PresetId::assistant())
        .await
        .expect("create");
    let mut stream = chat_app
        .send(conv, UserInput::text("Check alpha and beta"))
        .await
        .expect("send");
    let mut out = String::new();
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text } => out.push_str(&text),
            ChatEvent::Done { .. } => break,
            ChatEvent::Error(err) => panic!("Gemini 2-step turn failed: {err:?}"),
            _ => {}
        }
    }
    assert_eq!(out, "Gemini verified both nodes.");

    let captured = gem_bodies
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(captured.len(), 2);
    let step1_body = &captured[0].1;
    assert_ne!(
        step1_body["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        json!(0),
        "gemini-2.5-pro must NEVER receive thinkingBudget: 0 on short prompts: {step1_body}"
    );
    assert!(
        step1_body["generationConfig"]
            .get("stopSequences")
            .is_none(),
        "Gemini native must NOT receive </tool_call> stopSequences"
    );

    let step2_body = &captured[1].1;
    let contents = step2_body["contents"].as_array().expect("contents");
    assert_eq!(
        contents.len(),
        3,
        "2 parallel functionResponses must be coalesced into 1 user turn (user, model, user): {contents:?}"
    );
    let model_parts = contents[1]["parts"].as_array().expect("model parts");
    assert_eq!(model_parts[0]["thoughtSignature"], "gem_sig_thought_01");
    assert_eq!(model_parts[1]["thoughtSignature"], "gem_sig_fc_01");
    assert_eq!(model_parts[2]["thoughtSignature"], "gem_sig_fc_02");
    let user_fn_parts = contents[2]["parts"]
        .as_array()
        .expect("coalesced user parts");
    assert_eq!(user_fn_parts.len(), 2);
    assert!(user_fn_parts[0].get("functionResponse").is_some());
    assert!(user_fn_parts[1].get("functionResponse").is_some());

    let mut raw_sdk_spec = ModelSpec::gemini("gemini-2.5-pro");
    raw_sdk_spec.set_base_url(format!("http://{addr}/v1beta"));
    raw_sdk_spec.set_api_key("AIzaSdkOnlyHeaderKey");
    let sdk_spec = match raw_sdk_spec {
        ModelSpec::Remote(r) => r,
        other => panic!("expected Remote spec, got {other:?}"),
    };
    let sdk_backend = SdkRemoteBackend::new(sdk_spec);
    let mut sdk_handle = sdk_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Hello SDK Gemini")],
            tools: vec![ToolSpec::new(
                ToolName::new("complex_tool"),
                "Complex schema tool",
                json!({
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "filter": {
                            "type": ["string", "null"],
                            "default": "all"
                        }
                    }
                }),
            )],
            ..GenerateRequest::default()
        })
        .await
        .expect("sdk generate");
    while let Some(ev) = sdk_handle.next_event().await {
        if matches!(ev, TokenEvent::Finish) {
            break;
        }
    }
    let captured_after_sdk = gem_bodies
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let (sdk_hdrs, sdk_body) = captured_after_sdk.last().expect("sdk request captured");
    assert_eq!(
        sdk_hdrs
            .get("x-goog-api-key")
            .map(|v| v.to_str().expect("ascii header")),
        Some("AIzaSdkOnlyHeaderKey")
    );
    assert!(
        !sdk_hdrs.contains_key("authorization"),
        "SdkRemoteBackend GeminiNative MUST NOT send Authorization: Bearer header alongside x-goog-api-key"
    );
    let sdk_params = &sdk_body["tools"][0]["functionDeclarations"][0]["parameters"];
    assert!(sdk_params.get("$schema").is_none());
    assert!(sdk_params.get("additionalProperties").is_none());
    assert!(sdk_params["properties"]["filter"].get("default").is_none());
    assert_eq!(sdk_params["properties"]["filter"]["type"], "string");
    assert_eq!(sdk_params["properties"]["filter"]["nullable"], true);

    srv.abort();
}

async fn verify_openai_and_anthropic_multimodal_delivery(
    addr: std::net::SocketAddr,
    png_bytes: &[u8],
    wav_bytes: &[u8],
    pdf_bytes: &[u8],
    captured_oai: &Arc<Mutex<Vec<Value>>>,
    captured_anth: &Arc<Mutex<Vec<Value>>>,
) {
    let expected_png_b64 = base64::engine::general_purpose::STANDARD.encode(png_bytes);
    let expected_wav_b64 = base64::engine::general_purpose::STANDARD.encode(wav_bytes);
    let expected_pdf_b64 = base64::engine::general_purpose::STANDARD.encode(pdf_bytes);

    let tmp_oai = tempfile::tempdir().expect("tmp");
    let app_oai = open_chat_app_with_backend(
        tmp_oai.path(),
        Arc::new(
            RemoteHttpBackend::new(
                format!("http://{addr}/v1/chat/completions"),
                "gpt-4o",
                Arc::new(ReqwestTransport::new()),
            )
            .with_protocol(ApiProviderProtocol::OpenAiCompatible),
        ),
        "gpt-4o",
    )
    .await;
    let png_att = app_oai
        .attachments()
        .store("diagram.png", png_bytes, Some("image/png"))
        .await
        .expect("store png");
    let wav_att = app_oai
        .attachments()
        .store("voice.wav", wav_bytes, Some("audio/wav"))
        .await
        .expect("store wav");
    let conv_oai = app_oai.create(PresetId::assistant()).await.expect("conv");
    let mut s_oai = app_oai
        .send(
            conv_oai,
            UserInput::with_attachments("Inspect image and audio", vec![png_att, wav_att]),
        )
        .await
        .expect("send oai");
    while let Some(ev) = s_oai.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }
    let oai_reqs = captured_oai
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let oai_user_content = oai_reqs[0]["messages"]
        .as_array()
        .expect("msgs")
        .iter()
        .find(|m| m["role"] == "user")
        .expect("user msg")["content"]
        .as_array()
        .expect(
            "OpenAI multimodal user content must be a JSON array, NOT literal [Image: ...] string",
        );
    assert!(oai_user_content.iter().any(|p| {
        p["type"] == "image_url"
            && p["image_url"]["url"] == format!("data:image/png;base64,{expected_png_b64}")
    }));
    assert!(oai_user_content.iter().any(|p| {
        p["type"] == "input_audio"
            && p["input_audio"]["format"] == "wav"
            && p["input_audio"]["data"] == expected_wav_b64
    }));

    let tmp_anth = tempfile::tempdir().expect("tmp");
    let app_anth = open_chat_app_with_backend(
        tmp_anth.path(),
        Arc::new(
            RemoteHttpBackend::new(
                format!("http://{addr}/v1/messages"),
                "claude-sonnet-4-5",
                Arc::new(ReqwestTransport::new()),
            )
            .with_api_key("sk-ant-mm")
            .with_protocol(ApiProviderProtocol::AnthropicMessages),
        ),
        "claude-sonnet-4-5",
    )
    .await;
    let png_att_a = app_anth
        .attachments()
        .store("diagram.png", png_bytes, Some("image/png"))
        .await
        .expect("store png");
    let pdf_att_a = app_anth
        .attachments()
        .store("spec.pdf", pdf_bytes, Some("application/pdf"))
        .await
        .expect("store pdf");
    let conv_anth = app_anth.create(PresetId::assistant()).await.expect("conv");
    let mut s_anth = app_anth
        .send(
            conv_anth,
            UserInput::with_attachments("Review diagram and PDF", vec![png_att_a, pdf_att_a]),
        )
        .await
        .expect("send anth");
    while let Some(ev) = s_anth.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }
    let anth_reqs = captured_anth
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let anth_blocks = anth_reqs[0]["messages"][0]["content"]
        .as_array()
        .expect("anthropic blocks");
    assert!(anth_blocks.iter().any(|b| {
        b["type"] == "image"
            && b["source"]["media_type"] == "image/png"
            && b["source"]["data"] == expected_png_b64
    }));
    assert!(anth_blocks.iter().any(|b| {
        b["type"] == "document"
            && b["source"]["media_type"] == "application/pdf"
            && b["source"]["data"] == expected_pdf_b64
    }));
}

#[tokio::test]
async fn test_gate_r_multimodal_png_and_wav_delivery_chat_app_and_sdk() {
    let png_bytes: Vec<u8> = vec![
        0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D',
        b'R',
    ];
    let wav_bytes: Vec<u8> = vec![
        b'R', b'I', b'F', b'F', 0x24, 0x00, 0x00, 0x00, b'W', b'A', b'V', b'E', b'f', b'm', b't',
        b' ',
    ];
    let pdf_bytes: Vec<u8> = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF".to_vec();
    let expected_png_b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
    let expected_wav_b64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);

    let captured_oai: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_anth: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_gem: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));

    let c_oai = Arc::clone(&captured_oai);
    let c_anth = Arc::clone(&captured_anth);
    let c_gem = Arc::clone(&captured_gem);

    let mm_router = Router::new()
        .route(
            "/v1/chat/completions",
            post(move |body: String| {
                let cap = Arc::clone(&c_oai);
                async move {
                    let v: Value = serde_json::from_str(&body).expect("oai json");
                    cap.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(v);
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Body::from(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"oai-mm-ok\"},\"finish_reason\":\"stop\"}]}\r\n\r\ndata: [DONE]\r\n\r\n",
                        ))
                        .expect("resp")
                }
            }),
        )
        .route(
            "/v1/messages",
            post(move |body: String| {
                let cap = Arc::clone(&c_anth);
                async move {
                    let v: Value = serde_json::from_str(&body).expect("anth json");
                    cap.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(v);
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Body::from(
                            "event: content_block_delta\r\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"anth-mm-ok\"}}\r\n\r\nevent: message_stop\r\ndata: {\"type\":\"message_stop\"}\r\n\r\n",
                        ))
                        .expect("resp")
                }
            }),
        )
        .route(
            "/v1beta/models/{*rest}",
            post(move |body: String| {
                let cap = Arc::clone(&c_gem);
                async move {
                    let v: Value = serde_json::from_str(&body).expect("gem json");
                    cap.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(v);
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Body::from(
                            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"gem-mm-ok\"}]},\"finishReason\":\"STOP\"}]}\r\n\r\n",
                        ))
                        .expect("resp")
                }
            }),
        );

    let (addr, srv) = spawn_axum_router(mm_router).await;
    verify_openai_and_anthropic_multimodal_delivery(
        addr,
        &png_bytes,
        &wav_bytes,
        &pdf_bytes,
        &captured_oai,
        &captured_anth,
    )
    .await;

    let tmp_gem = tempfile::tempdir().expect("tmp");
    let app_gem = open_chat_app_with_backend(
        tmp_gem.path(),
        Arc::new(
            RemoteHttpBackend::new(
                format!("http://{addr}/v1beta"),
                "gemini-2.5-flash",
                Arc::new(ReqwestTransport::new()),
            )
            .with_api_key("AIzaGemMm")
            .with_protocol(ApiProviderProtocol::GeminiNative),
        ),
        "gemini-2.5-flash",
    )
    .await;
    let png_att_g = app_gem
        .attachments()
        .store("diagram.png", &png_bytes, Some("image/png"))
        .await
        .expect("store png");
    let wav_att_g = app_gem
        .attachments()
        .store("voice.wav", &wav_bytes, Some("audio/wav"))
        .await
        .expect("store wav");
    let conv_gem = app_gem.create(PresetId::assistant()).await.expect("conv");
    let mut s_gem = app_gem
        .send(
            conv_gem,
            UserInput::with_attachments("Inspect PNG and WAV", vec![png_att_g, wav_att_g]),
        )
        .await
        .expect("send gem");
    while let Some(ev) = s_gem.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }
    let gem_reqs = captured_gem
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let gem_parts = gem_reqs[0]["contents"][0]["parts"]
        .as_array()
        .expect("gemini parts");
    assert!(gem_parts.iter().any(|p| {
        p["inlineData"]["mimeType"] == "image/png" && p["inlineData"]["data"] == expected_png_b64
    }));
    assert!(gem_parts.iter().any(|p| {
        p["inlineData"]["mimeType"] == "audio/wav" && p["inlineData"]["data"] == expected_wav_b64
    }));

    let media_ref = flm_tokenizer::MediaRef::from_bytes(&png_bytes);
    let mut raw_sdk_mm_spec = ModelSpec::gemini("gemini-2.5-flash");
    raw_sdk_mm_spec.set_base_url(format!("http://{addr}/v1beta"));
    raw_sdk_mm_spec.set_api_key("AIzaGemSdkMm");
    let sdk_remote = match raw_sdk_mm_spec {
        ModelSpec::Remote(r) => SdkRemoteBackend::new(r),
        other => panic!("unexpected {other:?}"),
    };
    let mut sdk_h = sdk_remote
        .generate(GenerateRequest {
            messages: vec![Message::user(format!(
                "Describe\n[Image: screenshot (final).png (image/png, sha256={})]",
                media_ref.to_hex()
            ))],
            ..GenerateRequest::default()
        })
        .await
        .expect("sdk mm generate");
    while let Some(ev) = sdk_h.next_event().await {
        if matches!(ev, TokenEvent::Finish) {
            break;
        }
    }
    let gem_reqs_after = captured_gem
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let sdk_gem_parts = gem_reqs_after.last().expect("sdk gem req")["contents"][0]["parts"]
        .as_array()
        .expect("parts");
    assert!(
        sdk_gem_parts.iter().any(|p| {
            p["inlineData"]["mimeType"] == "image/png"
                && p["inlineData"]["data"] == expected_png_b64
        }),
        "SdkRemoteBackend must parse ConversationTree filename marker with clean 'image/png' MIME, got: {sdk_gem_parts:?}"
    );

    srv.abort();
}

async fn verify_sse_resumption_and_fin_guards() {
    // (A1) Cross-completion Last-Event-ID mismatch (cmpl_B must NEVER splice onto cmpl_A!)
    let (sp_addr, splice_attempts, sp_srv) = spawn_cross_completion_mismatch_server().await;
    let sp_backend = RemoteHttpBackend::new(
        format!("http://{sp_addr}/v1/chat/completions"),
        "ferrislm-local-peer",
        Arc::new(ReqwestTransport::new()),
    )
    .with_retry_policy(RetryPolicy {
        base_delay_ms: 10,
        max_single_delay_ms: 25,
        max_retry_duration_ms: 1_000,
        max_attempts: 3,
        stream_chunk_idle_timeout_ms: 1_000,
    });
    let mut sp_handle = sp_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Stream cmpl_A")],
            ..GenerateRequest::default()
        })
        .await
        .expect("start cmpl_A");
    let mut sp_text = String::new();
    let mut sp_saw_err = false;
    while let Some(ev) = sp_handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => sp_text.push_str(&c),
            TokenEvent::Error(_) => {
                sp_saw_err = true;
                break;
            }
            TokenEvent::Finish => break,
            _ => {}
        }
    }
    assert!(
        !sp_text.contains("SPLICE_POISON") && !sp_text.contains("WRONG_"),
        "Cross-completion reconnect MUST NEVER splice cmpl_B onto cmpl_A! Got: {sp_text:?}"
    );
    assert!(sp_saw_err, "Cross-completion mismatch must emit error");
    assert_eq!(splice_attempts.load(Ordering::SeqCst), 2);
    sp_srv.abort();

    // (A2) HTTP 410 Gone on Last-Event-ID resume must fail immediately without extra retry loops
    let (g410_addr, g410_attempts, g410_srv) = spawn_http_410_gone_resume_server().await;
    let g410_backend = RemoteHttpBackend::new(
        format!("http://{g410_addr}/v1/chat/completions"),
        "ferrislm-local-peer",
        Arc::new(ReqwestTransport::new()),
    )
    .with_retry_policy(RetryPolicy {
        base_delay_ms: 10,
        max_single_delay_ms: 25,
        max_retry_duration_ms: 1_000,
        max_attempts: 4,
        stream_chunk_idle_timeout_ms: 1_000,
    });
    let mut g410_handle = g410_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Stream cmpl_410")],
            ..GenerateRequest::default()
        })
        .await
        .expect("start cmpl_410");
    let mut g410_saw_err = false;
    while let Some(ev) = g410_handle.next_event().await {
        if matches!(ev, TokenEvent::Error(_)) {
            g410_saw_err = true;
            break;
        }
    }
    assert!(g410_saw_err);
    assert_eq!(
        g410_attempts.load(Ordering::SeqCst),
        2,
        "HTTP 410 Gone on resume must fail immediately without further retries"
    );
    g410_srv.abort();

    // (B) Mid-line TCP FIN truncated JSON discarded (zero raw JSON in assistant output!)
    let (fin_addr, fin_srv) = spawn_mid_line_fin_server().await;
    let fin_backend = RemoteHttpBackend::new(
        format!("http://{fin_addr}/v1/chat/completions"),
        "gpt-4o",
        Arc::new(ReqwestTransport::new()),
    )
    .with_retry_policy(RetryPolicy {
        base_delay_ms: 10,
        max_single_delay_ms: 20,
        max_retry_duration_ms: 200,
        max_attempts: 2,
        stream_chunk_idle_timeout_ms: 500,
    });
    let mut fin_handle = fin_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Test mid-line FIN")],
            ..GenerateRequest::default()
        })
        .await
        .expect("start fin stream");
    let mut fin_text = String::new();
    let mut fin_saw_err = false;
    while let Some(ev) = fin_handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => fin_text.push_str(&c),
            TokenEvent::Error(_) => {
                fin_saw_err = true;
                break;
            }
            TokenEvent::Finish => break,
            _ => {}
        }
    }
    assert!(
        !fin_text.contains("{\"id\"") && !fin_text.contains("TRUNCATED_JSON"),
        "Mid-line TCP FIN truncated SSE line MUST be discarded: {fin_text:?}"
    );
    assert_eq!(fin_text, "CleanPrefix");
    assert!(fin_saw_err);
    fin_srv.abort();
}

#[tokio::test]
async fn test_gate_r_mobile_resilience_cross_completion_eof_gzip_slow_uplink_and_fast_failover() {
    verify_sse_resumption_and_fin_guards().await;

    // (C) Streaming Content-Encoding: gzip SSE decoding
    let (gz_addr, gz_srv) = spawn_gzip_sse_server().await;
    let gz_backend = RemoteHttpBackend::new(
        format!("http://{gz_addr}/v1/chat/completions"),
        "gpt-4o-mini",
        Arc::new(ReqwestTransport::new()),
    );
    let mut gz_handle = gz_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Compress SSE")],
            ..GenerateRequest::default()
        })
        .await
        .expect("start gzip stream");
    let mut gz_text = String::new();
    while let Some(ev) = gz_handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => gz_text.push_str(&c),
            TokenEvent::Finish => break,
            other => panic!("unexpected gzip stream event: {other:?}"),
        }
    }
    assert_eq!(gz_text, "Gzipped mobile SSE works!");
    gz_srv.abort();

    // (D) Slow-uplink large payload succeeding without premature chunk-idle abort
    let (slow_up_addr, slow_up_calls, slow_up_srv) = spawn_slow_uplink_server().await;
    let slow_up_backend = RemoteHttpBackend::new(
        format!("http://{slow_up_addr}/v1/chat/completions"),
        "gpt-4o",
        Arc::new(ReqwestTransport::new().with_chunk_idle_timeout(Duration::from_millis(120))),
    )
    .with_retry_policy(RetryPolicy {
        base_delay_ms: 15,
        max_single_delay_ms: 40,
        max_retry_duration_ms: 2_000,
        max_attempts: 3,
        stream_chunk_idle_timeout_ms: 120,
    });
    let large_prompt = "X".repeat(128 * 1024);
    let mut slow_up_handle = slow_up_backend
        .generate(GenerateRequest {
            messages: vec![Message::user(large_prompt)],
            ..GenerateRequest::default()
        })
        .await
        .expect("slow uplink must NOT abort during upload");
    let mut slow_up_text = String::new();
    while let Some(ev) = slow_up_handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => slow_up_text.push_str(&c),
            TokenEvent::Finish => break,
            other => panic!("unexpected slow uplink event: {other:?}"),
        }
    }
    assert_eq!(slow_up_text, "Slow uplink succeeded!");
    assert_eq!(slow_up_calls.load(Ordering::SeqCst), 1);
    slow_up_srv.abort();

    // (E) Immediate local failover on HTTP 429 Retry-After: 120 when FallbackToLocalOnQuotaOrOffline is active
    let (ra_addr, ra120_calls, ra_srv) = spawn_retry_after_120_server().await;
    let local_fb = Arc::new(MockBackend::new(
        vec!["Instant local fallback reply!".to_owned()],
        8192,
    ));
    let remote_ra120 = Arc::new(RemoteHttpBackend::new(
        format!("http://{ra_addr}/v1/chat/completions"),
        "gpt-4o",
        Arc::new(ReqwestTransport::new()),
    ));
    let router = BackendRouter::new(local_fb)
        .with_failover_policy(FailoverPolicy::FallbackToLocalOnQuotaOrOffline);
    router
        .switch_backend(BackendTarget::Remote(remote_ra120))
        .expect("switch to remote_ra120");

    let t0 = Instant::now();
    let mut fb_handle = tokio::time::timeout(
        Duration::from_millis(800),
        router.generate(GenerateRequest {
            messages: vec![Message::user("Fail over fast")],
            ..GenerateRequest::default()
        }),
    )
    .await
    .expect("FallbackToLocalOnQuotaOrOffline MUST NOT sleep 120s on Retry-After: 120!")
    .expect("local fallback handle");
    let mut fb_text = String::new();
    while let Some(ev) = fb_handle.next_event().await {
        if let TokenEvent::Content(c) = ev {
            fb_text.push_str(&c);
        }
    }
    assert_eq!(fb_text, "Instant local fallback reply!");
    assert!(t0.elapsed() < Duration::from_millis(800));
    assert_eq!(ra120_calls.load(Ordering::SeqCst), 1);
    assert!(router.connection_state().is_fell_back_to_local());
    ra_srv.abort();
}
