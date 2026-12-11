// verification-level: V5
#![forbid(unsafe_code)]
//! Wave R1-B Adversarial Remediation Gate R Suite (`flm-chat`: `[P0-1]`, `[P1-1]`, `[P1-2]`,
//! `[P1-3]`, `[P1-4]`, `[P1-5]`, `[P1-7]`, `[P1-8]`, `[P1-9]`, `[P2-2]`, `[P2-4]`).

use std::{
    error::Error as StdError,
    io::Write as _,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Router,
    body::Body,
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode},
    response::Response,
    routing::{delete, get, post},
};
use flate2::{Compression, write::GzEncoder};
use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend,
    Message, MessageId, MessageMeta, Role, TokenCount, ToolCallId,
    backend::{GenerationHandle, NextEventFuture, TokenEvent},
    types::{AnthropicReasoningBlock, ProviderReasoningMeta, record_message_provider_meta},
};
use flm_chat::{
    AttachmentStore, BackendRouter, BackendTarget, ChatApp, ChatConfig, ChatEvent,
    DEFAULT_MAX_ATTACHMENT_BYTES, PresetId, UserInput,
    attachments::{MAX_GLOBAL_BLOB_CACHE_ENTRIES, global_blob_cache_stats},
    backend::FailoverPolicy,
    remote_providers::{
        ApiProviderProtocol, build_anthropic_messages_body, build_gemini_native_body_for_model,
        build_openai_compatible_body_with_context, is_flm_serve_endpoint,
        probe_remote_model_capabilities,
    },
    remote_transport::{
        HEADER_FLM_COMPLETION_ID, HEADER_LAST_EVENT_ID, MAX_SSE_FRAME_BYTES, RemoteHttpBackend,
        ReqwestTransport, RetryPolicy, SseLineParser, decode_possibly_gzipped_utf8_bounded,
    },
};
use flm_config::tiers::CloudProviderPreset;
use serde_json::{Value, json};

type TestResult = Result<(), Box<dyn StdError>>;

fn mpsc_to_sse_body(rx: tokio::sync::mpsc::Receiver<axum::body::Bytes>) -> Body {
    let stream = futures::stream::unfold(rx, |mut rx| async move {
        let chunk = rx.recv().await?;
        Some((Ok::<axum::body::Bytes, std::io::Error>(chunk), rx))
    });
    Body::from_stream(stream)
}

async fn spawn_router(
    router: Router,
) -> Result<(std::net::SocketAddr, tokio::task::JoinHandle<()>), std::io::Error> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::trace!(error = %err, "test axum server stopped");
        }
    });
    Ok((addr, handle))
}

fn gzip_compress_member(plain: &[u8]) -> Result<Vec<u8>, std::io::Error> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(plain)?;
    enc.finish()
}

#[derive(Debug)]
struct InspectingLocalFallback {
    seen_prompts: Arc<Mutex<Vec<String>>>,
    caps: BackendCaps,
}

struct SingleReplyHandle(Option<TokenEvent>, bool);

impl std::fmt::Debug for SingleReplyHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingleReplyHandle").finish_non_exhaustive()
    }
}

impl GenerationHandle for SingleReplyHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if let Some(ev) = self.0.take() {
                return Some(ev);
            }
            if !self.1 {
                self.1 = true;
                return Some(TokenEvent::Finish);
            }
            None
        })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for InspectingLocalFallback {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &'static str {
        "edge0-8b"
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let combined = req
            .messages
            .iter()
            .filter(|m| m.role == Role::User)
            .map(Message::content_text)
            .collect::<Vec<_>>()
            .join("\n");
        self.seen_prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(combined);
        Box::pin(async move {
            let h: Box<dyn GenerationHandle> = Box::new(SingleReplyHandle(
                Some(TokenEvent::Content(
                    "Local PDF fallback summary!".to_owned(),
                )),
                false,
            ));
            Ok(h)
        })
    }
}

#[tokio::test]
async fn gate_r_p0_1_zip_bomb_rejected_across_sse_error_and_probe() -> TestResult {
    let ten_mib_zeroes = vec![0u8; 10 * 1024 * 1024];
    let compressed_bomb = gzip_compress_member(&ten_mib_zeroes)?;
    assert!(compressed_bomb.len() < 32 * 1024);
    drop(ten_mib_zeroes);
    assert!(decode_possibly_gzipped_utf8_bounded(&compressed_bomb, true, 256 * 1024).is_err());

    let bomb_sse = compressed_bomb.clone();
    let bomb_err = compressed_bomb.clone();
    let bomb_probe = compressed_bomb;

    let app = Router::new()
        .route(
            "/v1/chat/completions",
            post(move || {
                let payload = bomb_sse.clone();
                async move {
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .header("content-encoding", "gzip")
                        .body(Body::from(payload))
                        .unwrap_or_else(|_e| Response::new(Body::empty()))
                }
            }),
        )
        .route(
            "/err_bomb/v1/chat/completions",
            post(move || {
                let payload = bomb_err.clone();
                async move {
                    Response::builder()
                        .status(StatusCode::BAD_GATEWAY)
                        .header("content-encoding", "gzip")
                        .body(Body::from(payload))
                        .unwrap_or_else(|_e| Response::new(Body::empty()))
                }
            }),
        )
        .route(
            "/probe_bomb/v1/models",
            get(move || {
                let payload = bomb_probe.clone();
                async move {
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "application/json")
                        .header("content-encoding", "gzip")
                        .body(Body::from(payload))
                        .unwrap_or_else(|_e| Response::new(Body::empty()))
                }
            }),
        );
    let (bomb_addr, bomb_srv) = spawn_router(app).await?;
    let fast_no_retry = RetryPolicy {
        max_attempts: 1,
        base_delay_ms: 5,
        max_single_delay_ms: 10,
        max_retry_duration_ms: 50,
        stream_chunk_idle_timeout_ms: 2_000,
    };

    let bomb_backend = RemoteHttpBackend::new(
        format!("http://{bomb_addr}/v1/chat/completions"),
        "gpt-4o",
        Arc::new(ReqwestTransport::new()),
    )
    .with_retry_policy(fast_no_retry);
    let bomb_res = bomb_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Trigger zip bomb")],
            ..GenerateRequest::default()
        })
        .await;
    let saw_bomb_rejection = match bomb_res {
        Err(err) => err.contains("exceeded") || err.contains("gzip"),
        Ok(mut handle) => {
            let mut rejected = false;
            while let Some(ev) = handle.next_event().await {
                if let TokenEvent::Error(err) = ev {
                    rejected = err.contains("exceeded") || err.contains("gzip");
                    break;
                }
            }
            rejected
        }
    };
    assert!(saw_bomb_rejection, "10 MiB 0x00 gzip bomb MUST be rejected");

    let err_bomb_backend = RemoteHttpBackend::new(
        format!("http://{bomb_addr}/err_bomb/v1/chat/completions"),
        "gpt-4o",
        Arc::new(ReqwestTransport::new()),
    )
    .with_retry_policy(fast_no_retry);
    let err_bomb_res = err_bomb_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Trigger 502 zip bomb")],
            ..GenerateRequest::default()
        })
        .await;
    let Err(err_msg) = err_bomb_res else {
        return Err("expected non-2xx zip-bomb response to fail safely".into());
    };
    assert!(
        err_msg.contains("502"),
        "expected HTTP 502 error diagnostic, got: {err_msg}"
    );

    let probed = probe_remote_model_capabilities(
        CloudProviderPreset::Custom,
        &format!("http://{bomb_addr}/probe_bomb/v1"),
        "gpt-4o",
        None,
        None,
    )
    .await;
    assert!(!probed.verified_from_live_api);
    bomb_srv.abort();
    Ok(())
}

#[tokio::test]
async fn gate_r_p1_1_multi_member_gzip_sse_decoded_and_sse_frame_cap_enforced() -> TestResult {
    let m1 = gzip_compress_member(
        b"data: {\"choices\":[{\"delta\":{\"content\":\"MemberOne \"}}]}\n\n",
    )?;
    let m2 = gzip_compress_member(
        b"data: {\"choices\":[{\"delta\":{\"content\":\"MemberTwo \"}}]}\n\n",
    )?;
    let m3 = gzip_compress_member(
        b"data: {\"choices\":[{\"delta\":{\"content\":\"MemberThree!\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
    )?;
    let mut concatenated = Vec::with_capacity(m1.len() + m2.len() + m3.len());
    concatenated.extend_from_slice(&m1);
    concatenated.extend_from_slice(&m2);
    concatenated.extend_from_slice(&m3);

    let multi_app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let full = concatenated.clone();
            async move {
                let (tx, rx) = tokio::sync::mpsc::channel::<axum::body::Bytes>(64);
                tokio::spawn(async move {
                    for piece in full.chunks(7) {
                        if tx
                            .send(axum::body::Bytes::copy_from_slice(piece))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                });
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .header("content-encoding", "gzip")
                    .body(mpsc_to_sse_body(rx))
                    .unwrap_or_else(|_e| Response::new(Body::empty()))
            }
        }),
    );
    let (multi_addr, multi_srv) = spawn_router(multi_app).await?;
    let multi_backend = RemoteHttpBackend::new(
        format!("http://{multi_addr}/v1/chat/completions"),
        "gpt-4o",
        Arc::new(ReqwestTransport::new()),
    );
    let mut multi_handle = multi_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Read multi-member gzip")],
            ..GenerateRequest::default()
        })
        .await?;
    let mut multi_text = String::new();
    while let Some(ev) = multi_handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => multi_text.push_str(&c),
            TokenEvent::Finish => break,
            other => panic!("unexpected multi-member event: {other:?}"),
        }
    }
    assert_eq!(multi_text, "MemberOne MemberTwo MemberThree!");
    multi_srv.abort();

    let mut parser = SseLineParser::new();
    let one_mib_no_nl = "A".repeat(1024 * 1024);
    let mut overflow_err = None;
    for _ in 0..9 {
        if let Err(err) = parser.try_push_str(&one_mib_no_nl) {
            overflow_err = Some(err);
            break;
        }
    }
    assert!(
        overflow_err
            .as_deref()
            .is_some_and(|e| e.contains(&MAX_SSE_FRAME_BYTES.to_string()))
    );
    Ok(())
}

#[test]
fn gate_r_p1_3_p1_4_p1_5_and_p1_7_wire_serializers() -> TestResult {
    let asst_msg = Message {
        id: MessageId::new("asst_interleaved_chat"),
        role: Role::Assistant,
        content: vec![
            ContentPart::Reasoning("Signed thought second".to_owned()),
            ContentPart::ToolCall {
                id: ToolCallId::new("toolu_chat_1"),
                name: "lookup".to_owned(),
                arguments: "{\"q\":\"rust\"}".to_owned(),
            },
        ],
        meta: MessageMeta {
            provider_reasoning_meta: Some(Box::new(ProviderReasoningMeta {
                anthropic_reasoning_blocks: vec![
                    AnthropicReasoningBlock::RedactedThinking {
                        data: "enc_redacted_0".to_owned(),
                    },
                    AnthropicReasoningBlock::Thinking {
                        thinking: "Signed thought second".to_owned(),
                        signature: "sig_chat_1".to_owned(),
                    },
                ],
                ..ProviderReasoningMeta::default()
            })),
            ..MessageMeta::default()
        },
    };
    let ant_req = GenerateRequest {
        messages: vec![
            Message::user("Start"),
            asst_msg,
            Message {
                id: MessageId::new("tool_res_chat_1"),
                role: Role::Tool,
                content: vec![ContentPart::ToolResult {
                    id: ToolCallId::new("toolu_chat_1"),
                    output: "ok".to_owned(),
                    is_error: false,
                }],
                meta: MessageMeta::default(),
            },
        ],
        enable_thinking: Some(true),
        ..GenerateRequest::default()
    };
    let ant_body: Value = serde_json::from_str(&build_anthropic_messages_body(
        "claude-sonnet-4-6",
        &ant_req,
    )?)?;
    let blocks = ant_body
        .pointer("/messages/1/content")
        .and_then(Value::as_array)
        .ok_or("missing assistant blocks")?;
    let types: Vec<&str> = blocks
        .iter()
        .filter_map(|b| b.get("type").and_then(Value::as_str))
        .collect();
    assert_eq!(types, vec!["redacted_thinking", "thinking", "tool_use"]);

    let gem_default_req = GenerateRequest {
        messages: vec![Message::user("Hello Gemini")],
        enable_thinking: None,
        ..GenerateRequest::default()
    };
    for non_thinking_slug in [
        "gemini-2.0-flash",
        "gemini-1.5-pro",
        "gemma-3-27b-it",
        "mystery-model-v1",
    ] {
        let parsed: Value = serde_json::from_str(&build_gemini_native_body_for_model(
            non_thinking_slug,
            &gem_default_req,
            32768,
        )?)?;
        assert!(parsed["generationConfig"].get("thinkingConfig").is_none());
    }
    for thinking_slug in [
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-3-pro-preview",
        "gemini-2.0-flash-thinking-exp",
    ] {
        let parsed: Value = serde_json::from_str(&build_gemini_native_body_for_model(
            thinking_slug,
            &gem_default_req,
            32768,
        )?)?;
        assert!(parsed["generationConfig"].get("thinkingConfig").is_some());
    }

    assert!(is_flm_serve_endpoint(
        ApiProviderProtocol::OpenAiCompatible,
        "http://192.168.1.44:8080/v1/chat/completions",
        "Qwen/Qwen2.5-7B-Instruct",
        Some(true),
    ));
    assert!(!is_flm_serve_endpoint(
        ApiProviderProtocol::OpenAiCompatible,
        "http://127.0.0.1:8000/v1/chat/completions",
        "Qwen/Qwen2.5-7B-Instruct",
        None,
    ));
    assert!(!is_flm_serve_endpoint(
        ApiProviderProtocol::OpenAiCompatible,
        "",
        "Qwen/Qwen2.5-7B-Instruct",
        None,
    ));
    assert!(is_flm_serve_endpoint(
        ApiProviderProtocol::OpenAiCompatible,
        "http://127.0.0.1:8080/v1/chat/completions",
        "flm-chat-local",
        None,
    ));

    let o3_high_body: Value = serde_json::from_str(&build_openai_compatible_body_with_context(
        "openai/o3:high",
        &GenerateRequest {
            messages: vec![Message::user("Reason")],
            max_tokens: Some(TokenCount::new(1024)),
            temperature: 0.7,
            ..GenerateRequest::default()
        },
        32768,
    )?)?;
    assert_eq!(o3_high_body["max_completion_tokens"], json!(1024));
    assert!(o3_high_body.get("max_tokens").is_none());
    assert!(o3_high_body.get("temperature").is_none());

    let openbmb_body: Value = serde_json::from_str(&build_openai_compatible_body_with_context(
        "openbmb/o1-coder",
        &GenerateRequest {
            messages: vec![Message::user("Code")],
            max_tokens: Some(TokenCount::new(512)),
            temperature: 0.2,
            ..GenerateRequest::default()
        },
        32768,
    )?)?;
    assert_eq!(openbmb_body["max_tokens"], json!(512));
    assert!(openbmb_body.get("max_completion_tokens").is_none());

    let mp4_hex =
        flm_tokenizer::MediaRef::from_bytes(b"\x00\x00\x00\x18ftypmp42fakevideo").to_hex();
    let png_hex = flm_tokenizer::MediaRef::from_bytes(b"\x89PNG\r\n\x1a\nbracket_png").to_hex();
    let mm_prompt = format!(
        "Compare [Image: diagram [final].png (image/png, sha256={png_hex})] with [Video: clip [v1].mp4 (video/mp4, sha256={mp4_hex})]"
    );
    let oai_mm: Value = serde_json::from_str(&build_openai_compatible_body_with_context(
        "gpt-4o",
        &GenerateRequest {
            messages: vec![Message::user(mm_prompt)],
            ..GenerateRequest::default()
        },
        32768,
    )?)?;
    let user_parts = oai_mm
        .pointer("/messages/0/content")
        .and_then(Value::as_array)
        .ok_or("missing user multimodal parts")?;
    assert!(user_parts.iter().any(|p| {
        p["type"] == "image_url"
            && p["image_url"]["url"]
                .as_str()
                .is_some_and(|u| u.starts_with("data:image/png;base64,"))
    }));
    assert!(!user_parts.iter().any(|p| {
        p["type"] == "image_url"
            && p["image_url"]["url"]
                .as_str()
                .is_some_and(|u| u.contains("video/mp4"))
    }));
    Ok(())
}

#[tokio::test]
async fn gate_r_p1_7_bounded_blob_cache_and_pdf_local_failover() -> TestResult {
    let tmp_att = tempfile::tempdir()?;
    let att_store =
        AttachmentStore::new(tmp_att.path().to_path_buf(), DEFAULT_MAX_ATTACHMENT_BYTES);
    for idx in 0..(MAX_GLOBAL_BLOB_CACHE_ENTRIES + 12) {
        let payload = format!("attachment-blob-cache-entry-{idx:04}").into_bytes();
        att_store
            .store(&format!("item_{idx}.txt"), &payload, Some("text/plain"))
            .await?;
    }
    let (cached_entries, cached_bytes) = global_blob_cache_stats();
    assert!(cached_entries <= MAX_GLOBAL_BLOB_CACHE_ENTRIES);
    assert!(cached_bytes < 1024 * 1024);

    let (quota_addr, quota_srv) = spawn_router(Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Response::builder()
                .status(StatusCode::TOO_MANY_REQUESTS)
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"error":{"message":"Quota exceeded","code":"insufficient_quota"}}"#,
                ))
                .unwrap_or_else(|_e| Response::new(Body::empty()))
        }),
    ))
    .await?;

    let seen_local_prompts = Arc::new(Mutex::new(Vec::new()));
    let local_fb: Arc<dyn InferenceBackend> = Arc::new(InspectingLocalFallback {
        seen_prompts: Arc::clone(&seen_local_prompts),
        caps: BackendCaps {
            supports_reasoning: false,
            supports_tools: false,
            max_context_length: TokenCount::new(8192),
            execution_path: ExecutionPath::CpuReference,
        },
    });
    let remote_primary = Arc::new(RemoteHttpBackend::new(
        format!("http://{quota_addr}/v1/chat/completions"),
        "gpt-4o",
        Arc::new(ReqwestTransport::new()),
    ));
    let router = BackendRouter::new(Arc::clone(&local_fb))
        .with_failover_policy(FailoverPolicy::FallbackToLocalOnQuotaOrOffline);
    router.switch_backend(BackendTarget::Remote(remote_primary))?;

    let tmp_chat = tempfile::tempdir()?;
    let router_backend: Arc<dyn InferenceBackend> = Arc::new(router);
    let app = ChatApp::open(
        ChatConfig::new(tmp_chat.path().to_path_buf()),
        router_backend,
    )
    .await?;
    let minimal_pdf = b"%PDF-1.4\n1 0 obj << /Type /Page >> endobj\nstream\nBT (CONFIDENTIAL_FAILOVER_TOKEN_777) Tj ET\nendstream\n%%EOF";
    let pdf_ref = app
        .save_attachment(
            "spec.pdf".to_owned(),
            minimal_pdf.to_vec(),
            Some("application/pdf".to_owned()),
        )
        .await?;
    let conv_id = app.create(PresetId::assistant()).await?;
    let mut turn_stream = app
        .send(
            conv_id,
            UserInput::with_attachments("Summarize PDF", vec![pdf_ref]),
        )
        .await?;
    let mut reply_text = String::new();
    while let Some(ev) = turn_stream.next().await {
        match ev {
            ChatEvent::Delta { text } | ChatEvent::AssistantDelta { text, .. } => {
                reply_text.push_str(&text);
            }
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }
    assert_eq!(reply_text, "Local PDF fallback summary!");
    let local_prompts = seen_local_prompts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert!(
        local_prompts
            .iter()
            .any(|p| p.contains("CONFIDENTIAL_FAILOVER_TOKEN_777")),
        "Local failover backend MUST receive preserved extracted PDF text: {local_prompts:?}"
    );
    quota_srv.abort();
    Ok(())
}

#[tokio::test]
async fn gate_r_p1_2_btw_and_message_meta_survive_past_1024_sideband_evictions() -> TestResult {
    let captured_btw_bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
    let btw_cap_clone = Arc::clone(&captured_btw_bodies);
    let (ant_addr, ant_srv) = spawn_router(Router::new().route(
        "/v1/messages",
        post(move |body: String| {
            let cap = Arc::clone(&btw_cap_clone);
            async move {
                let parsed: Value =
                    serde_json::from_str(&body).unwrap_or_else(|_e| Value::Object(serde_json::Map::new()));
                let call_idx = {
                    let mut g = cap.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let n = g.len();
                    g.push(parsed);
                    n
                };
                let sse = if call_idx == 0 {
                    concat!(
                        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"Parent deep thought.\",\"signature\":\"sig_parent_persisted\"}}\n\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Parent answer.\"}}\n\n",
                        "data: {\"type\":\"message_stop\"}\n\n"
                    )
                } else {
                    concat!(
                        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Btw side answer.\"}}\n\n",
                        "data: {\"type\":\"message_stop\"}\n\n"
                    )
                };
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from(sse))
                    .unwrap_or_else(|_e| Response::new(Body::empty()))
            }
        }),
    ))
    .await?;

    let ant_backend: Arc<dyn InferenceBackend> = Arc::new(
        RemoteHttpBackend::new(
            format!("http://{ant_addr}/v1/messages"),
            "claude-sonnet-4-6",
            Arc::new(ReqwestTransport::new()),
        )
        .with_api_key("sk-ant-btw")
        .with_protocol(ApiProviderProtocol::AnthropicMessages),
    );
    let tmp_btw = tempfile::tempdir()?;
    let btw_app = ChatApp::open(ChatConfig::new(tmp_btw.path().to_path_buf()), ant_backend).await?;
    let btw_conv = btw_app.create(PresetId::assistant()).await?;
    let mut s1 = btw_app
        .send(btw_conv.clone(), UserInput::text("Initial parent question"))
        .await?;
    while let Some(ev) = s1.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }

    for flood_idx in 0..1_100usize {
        record_message_provider_meta(
            &MessageId::new(format!("flood_msg_{flood_idx}")),
            ProviderReasoningMeta {
                gemini_thought_signature: Some("flood".to_owned()),
                ..ProviderReasoningMeta::default()
            },
        );
    }

    let btw_outcome = btw_app
        .execute_btw_query(&btw_conv, "Quick side question via /btw".to_owned())
        .await?;
    assert!(format!("{btw_outcome:?}").contains("Btw side answer."));

    let bodies = captured_btw_bodies
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let btw_req_body = bodies
        .iter()
        .rev()
        .find(|b| b.to_string().contains("Quick side question via /btw"))
        .ok_or("missing /btw request body")?;
    let btw_asst_blocks = btw_req_body
        .pointer("/messages/1/content")
        .and_then(Value::as_array)
        .ok_or("missing /btw assistant blocks")?;
    assert!(
        btw_asst_blocks
            .iter()
            .any(|b| b["type"] == "thinking" && b["signature"] == "sig_parent_persisted"),
        "/btw MUST preserve parent assistant signatures via Some(tree): {btw_asst_blocks:?}"
    );
    ant_srv.abort();
    Ok(())
}

#[tokio::test]
async fn gate_r_p1_8_over_600_chunks_lossless_and_p1_9_p2_2_delete_guards() -> TestResult {
    let mut many_chunks: Vec<Vec<u8>> = (0..640usize)
        .map(|idx| {
            format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"c{idx},\"}},\"finish_reason\":null}}]}}\n\n"
            )
            .into_bytes()
        })
        .collect();
    many_chunks.push(
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_after_640\",\"function\":{\"name\":\"verify_tail\",\"arguments\":\"{\\\"n\\\":640}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
            .to_vec(),
    );
    many_chunks.push(b"data: [DONE]\n\n".to_vec());

    let buffered_backend = RemoteHttpBackend::new(
        "http://127.0.0.1:19999/v1/chat/completions",
        "gpt-4o",
        Arc::new(ReqwestTransport::with_mock_sse_chunks(many_chunks)),
    );
    let mut lossless_handle = buffered_backend
        .generate_buffered_lossless(GenerateRequest {
            messages: vec![Message::user("Stream 640 chunks")],
            ..GenerateRequest::default()
        })
        .await?;
    let mut assembled = String::new();
    let mut saw_finish = false;
    while let Some(ev) = lossless_handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => assembled.push_str(&c),
            TokenEvent::Finish => {
                saw_finish = true;
                break;
            }
            other => panic!("unexpected lossless event: {other:?}"),
        }
    }
    assert!(saw_finish);
    assert!(
        assembled.contains("c0,")
            && assembled.contains("c512,")
            && assembled.contains("c639,")
            && assembled.contains("call_after_640")
    );

    let delete_paths = Arc::new(Mutex::new(Vec::<String>::new()));
    let del_paths_clone = Arc::clone(&delete_paths);
    let post_mode = Arc::new(AtomicUsize::new(0));
    let post_mode_clone = Arc::clone(&post_mode);

    let del_router = Router::new()
        .route(
            "/v1/chat/completions",
            post(move || {
                let m = post_mode_clone.fetch_add(1, Ordering::SeqCst);
                async move {
                    let cid_hdr = match m {
                        0 => "..",
                        1 => "id:with:colon",
                        _ => "cmpl_drop_cleanup",
                    };
                    let (tx, rx) = tokio::sync::mpsc::channel::<axum::body::Bytes>(8);
                    tokio::spawn(async move {
                        if tx
                            .send(axum::body::Bytes::from_static(
                                b"data: {\"choices\":[{\"delta\":{\"content\":\"FirstTok \"}}]}\n\n",
                            ))
                            .await
                            .is_err()
                        {
                            return;
                        }
                        tokio::time::sleep(Duration::from_secs(10)).await;
                    });
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .header(HEADER_FLM_COMPLETION_ID, cid_hdr)
                        .body(mpsc_to_sse_body(rx))
                        .unwrap_or_else(|_e| Response::new(Body::empty()))
                }
            }),
        )
        .fallback(delete(move |uri: axum::http::Uri| {
            let paths = Arc::clone(&del_paths_clone);
            async move {
                paths
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(uri.path().to_owned());
                StatusCode::OK
            }
        }));
    let (del_addr, del_srv) = spawn_router(del_router).await?;
    let del_backend = RemoteHttpBackend::new(
        format!("http://{del_addr}/v1/chat/completions"),
        "flm-local",
        Arc::new(ReqwestTransport::new()),
    )
    .with_flm_serve_mode(true);

    let mut h_dotdot = del_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Attempt traversal")],
            ..GenerateRequest::default()
        })
        .await?;
    assert_eq!(
        h_dotdot.next_event().await,
        Some(TokenEvent::Content("FirstTok ".to_owned()))
    );
    h_dotdot.abort();
    drop(h_dotdot);
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(
        delete_paths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty()
    );

    let mut h_colon = del_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Colon ID")],
            ..GenerateRequest::default()
        })
        .await?;
    assert_eq!(
        h_colon.next_event().await,
        Some(TokenEvent::Content("FirstTok ".to_owned()))
    );
    h_colon.abort();
    drop(h_colon);
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(
        delete_paths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_slice(),
        &["/v1/chat/completions/id%3Awith%3Acolon"]
    );

    {
        let mut h_drop = del_backend
            .generate(GenerateRequest {
                messages: vec![Message::user("Drop without abort")],
                ..GenerateRequest::default()
            })
            .await?;
        assert_eq!(
            h_drop.next_event().await,
            Some(TokenEvent::Content("FirstTok ".to_owned()))
        );
    }
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(
        delete_paths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_slice(),
        &[
            "/v1/chat/completions/id%3Awith%3Acolon",
            "/v1/chat/completions/cmpl_drop_cleanup",
        ]
    );
    del_srv.abort();
    Ok(())
}

#[tokio::test]
async fn gate_r_p2_4_proxy_header_vs_sse_event_id_prefix_consistency() -> TestResult {
    let proxy_calls = Arc::new(AtomicUsize::new(0));
    let proxy_router = Router::new()
        .route(
            "/v1/chat/completions",
            post(
                move |State(cnt): State<Arc<AtomicUsize>>, headers: HeaderMap| async move {
                    let call = cnt.fetch_add(1, Ordering::SeqCst);
                    let mut resp = if call == 0 {
                        Response::new(Body::from(
                            "id: cmpl_A:0\r\ndata: {\"id\":\"cmpl_A\",\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\r\n\r\n",
                        ))
                    } else {
                        assert_eq!(
                            headers.get(HEADER_LAST_EVENT_ID).map(HeaderValue::as_bytes),
                            Some(&b"cmpl_A:0"[..])
                        );
                        Response::new(Body::from(concat!(
                            "id: cmpl_A:1\r\ndata: {\"id\":\"cmpl_A\",\"choices\":[{\"delta\":{\"content\":\"Proxy!\"}}]}\r\n\r\n",
                            "data: [DONE]\r\n\r\n"
                        )))
                    };
                    *resp.status_mut() = StatusCode::OK;
                    resp.headers_mut().insert(
                        axum::http::header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    resp.headers_mut().insert(
                        HEADER_FLM_COMPLETION_ID,
                        HeaderValue::from_static("proxy_gateway_req_77"),
                    );
                    resp
                },
            ),
        )
        .with_state(Arc::clone(&proxy_calls));
    let (proxy_addr, proxy_srv) = spawn_router(proxy_router).await?;
    let proxy_backend = RemoteHttpBackend::new(
        format!("http://{proxy_addr}/v1/chat/completions"),
        "flm-proxy-test",
        Arc::new(ReqwestTransport::new()),
    )
    .with_flm_serve_mode(true)
    .with_retry_policy(RetryPolicy {
        base_delay_ms: 10,
        max_single_delay_ms: 25,
        max_retry_duration_ms: 1_500,
        max_attempts: 3,
        stream_chunk_idle_timeout_ms: 1_000,
    });
    let mut proxy_handle = proxy_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Test proxy header vs SSE id prefix")],
            ..GenerateRequest::default()
        })
        .await?;
    let mut proxy_text = String::new();
    while let Some(ev) = proxy_handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => proxy_text.push_str(&c),
            TokenEvent::Finish => break,
            other => panic!("unexpected proxy stream event: {other:?}"),
        }
    }
    assert_eq!(proxy_text, "Hello Proxy!");
    assert_eq!(proxy_calls.load(Ordering::SeqCst), 2);
    proxy_srv.abort();
    Ok(())
}

#[tokio::test]
async fn gate_r_r1c_f1_gzip_sync_flush_20k_sse_frame_drains_completely_before_next_chunk()
-> TestResult {
    // 350 repeated 47-byte SSE frames = 16,450 bytes (> 16,384 GZIP_SCRATCH_CHUNK_BYTES) where the
    // final LZ77 match token crosses byte 16,384 at the end of the compressed chunk (`chunk` reaches `&[]`
    // with `produced == 16_384`), stranding the 350th SSE frame's trailing `}}\n\n` inside `Decompress`!
    let single_ev = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
    let first_batch = single_ev.repeat(350);
    let all_350_received = Arc::new(tokio::sync::Notify::new());
    let all_350_srv = Arc::clone(&all_350_received);

    let sync_app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let batch_one = first_batch.clone();
            let notify_done = Arc::clone(&all_350_srv);
            async move {
                let (tx, rx) = tokio::sync::mpsc::channel::<axum::body::Bytes>(8);
                tokio::spawn(async move {
                    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
                    if enc.write_all(batch_one.as_bytes()).is_err() || enc.flush().is_err() {
                        return;
                    }
                    let flushed_chunk = std::mem::take(enc.get_mut());
                    let split_at = flushed_chunk.len().saturating_sub(5);
                    if tx
                        .send(axum::body::Bytes::copy_from_slice(
                            flushed_chunk.get(..split_at).unwrap_or(&flushed_chunk),
                        ))
                        .await
                        .is_err()
                    {
                        return;
                    }
                    notify_done.notified().await;
                    if let Some(sync_tail) = flushed_chunk.get(split_at..)
                        && !sync_tail.is_empty()
                        && tx
                            .send(axum::body::Bytes::copy_from_slice(sync_tail))
                            .await
                            .is_err()
                    {
                        return;
                    }
                    if enc
                        .write_all(
                            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                        )
                        .is_err()
                    {
                        return;
                    }
                    match enc.finish() {
                        Ok(final_bytes) => {
                            if let Err(err) = tx.send(axum::body::Bytes::from(final_bytes)).await {
                                tracing::trace!(error = %err, "sync gzip test rx closed");
                            }
                        }
                        Err(err) => {
                            tracing::warn!(error = %err, "sync gzip encoder finish failed");
                        }
                    }
                });
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .header("content-encoding", "gzip")
                    .body(mpsc_to_sse_body(rx))
                    .unwrap_or_else(|_e| Response::new(Body::empty()))
            }
        }),
    );
    let (sync_addr, sync_srv) = spawn_router(sync_app).await?;
    let sync_backend = RemoteHttpBackend::new(
        format!("http://{sync_addr}/v1/chat/completions"),
        "gpt-4o",
        Arc::new(ReqwestTransport::new()),
    );
    let mut handle = sync_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Stream sync-flushed gzip batch")],
            ..GenerateRequest::default()
        })
        .await?;
    let mut count_a = 0usize;
    while count_a < 350 {
        let ev = tokio::time::timeout(Duration::from_millis(800), handle.next_event())
            .await
            .map_err(|_elapsed| {
                format!(
                    "gzip Sync-flush stranded bytes at {count_a}/350 events inside Decompress window!"
                )
            })?;
        if let Some(TokenEvent::Content(c)) = ev {
            count_a += c.len();
        } else {
            return Err(format!("unexpected event before 350 chars: {ev:?}").into());
        }
    }
    assert_eq!(count_a, 350);
    all_350_received.notify_one();
    assert_eq!(handle.next_event().await, Some(TokenEvent::Finish));
    sync_srv.abort();
    Ok(())
}

#[tokio::test]
async fn gate_r_r1c_f4_chat_max_tokens_cutoff_never_coerces_buffered_tool_calls_to_empty_object()
-> TestResult {
    use flm_chat::{remote_providers::ProviderStreamAccumulator, remote_transport::SseFrame};

    for frames in [
        vec![
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c_len","function":{"name":"delete_item","arguments":""}}]},"finish_reason":"length"}]}"#,
        ],
        vec![
            r#"{"type":"message_start","message":{"id":"msg_1"}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_len","name":"delete_item","input":{}}}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}"#,
            r#"{"type":"message_stop"}"#,
        ],
        vec![
            r#"{"candidates":[{"content":{"parts":[{"functionCall":{"name":"delete_item"}}]},"finishReason":"MAX_TOKENS"}]}"#,
        ],
    ] {
        let mut acc = ProviderStreamAccumulator::new();
        let mut evs = std::collections::VecDeque::new();
        for data in frames {
            acc.process_frame(
                &SseFrame {
                    event: None,
                    data: data.to_owned(),
                    is_done: false,
                },
                &mut evs,
            );
        }
        acc.finish(&mut evs);
        assert!(acc.truncated_by_max_tokens());
        acc.discard_uncommitted_tool_calls();
        assert!(!acc.truncated_by_max_tokens());
        let text: String = evs
            .into_iter()
            .filter_map(|e| match e {
                TokenEvent::Content(c) => Some(c),
                _ => None,
            })
            .collect();
        assert!(
            text.contains("<<<UNPARSEABLE_SSE_ARGS>>>"),
            "ProviderStreamAccumulator must flag max_tokens tool call malformed: {text}"
        );
    }

    // Also verify SinglePassSseFrameProcessor end-to-end via RemoteHttpBackend on Anthropic `max_tokens`
    let (ant_addr, ant_srv) = spawn_router(Router::new().route(
        "/v1/messages",
        post(|| async {
            let sse = concat!(
                "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_live_cut\",\"name\":\"delete_item\",\"input\":{}}}\n\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}\n\n",
                "data: {\"type\":\"message_stop\"}\n\n"
            );
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(Body::from(sse))
                .unwrap_or_else(|_e| Response::new(Body::empty()))
        }),
    ))
    .await?;
    let live_backend = RemoteHttpBackend::new(
        format!("http://{ant_addr}/v1/messages"),
        "claude-sonnet-4-6",
        Arc::new(ReqwestTransport::new()),
    )
    .with_api_key("sk-ant-test")
    .with_protocol(ApiProviderProtocol::AnthropicMessages);
    let mut live_h = live_backend
        .generate(GenerateRequest {
            messages: vec![Message::user("Cutoff tool call")],
            ..GenerateRequest::default()
        })
        .await?;
    let mut live_out = String::new();
    while let Some(ev) = live_h.next_event().await {
        if let TokenEvent::Content(c) = ev {
            live_out.push_str(&c);
        }
    }
    assert!(
        live_out.contains("<<<UNPARSEABLE_SSE_ARGS>>>"),
        "SinglePassSseFrameProcessor must never coerce max_tokens cutoff tool call to {{}}: {live_out}"
    );
    ant_srv.abort();
    Ok(())
}
