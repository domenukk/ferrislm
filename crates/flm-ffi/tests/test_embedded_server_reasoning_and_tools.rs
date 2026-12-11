// verification-level: V5
//! Integration tests for embedded server reasoning, tools, UDS, and mobile policy.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fmt::Write as _,
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    path::Path,
    sync::Arc,
};

use flm_ffi::api::embedded_server::{
    AppServeBackendAdapter, EmbeddedServerConfigDto, EmbeddedServerMobilePolicyDto,
    MobileAdmissionDecision, MobileDeviceTelemetryDto, MountedModelMetadata,
    build_advertised_urls_for_interfaces, build_connection_env_snippets,
    evaluate_mobile_admission_policy, generate_named_api_key, get_embedded_server_status,
    set_embedded_server_mobile_policy, start_embedded_server, stop_embedded_server,
    update_embedded_server_mobile_telemetry,
};
use flm_serve::backend::{
    ChatTemplateStyle, InferenceBackend, ModelDescriptor, Tokenizer,
    flm_tokenizer::{self, bpe::BpeTokenizer, chat_template::ToolSpec},
};
#[cfg(unix)]
use tokio::net::UnixStream;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

struct RawHttpResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: String,
}

async fn send_tcp_http_request(
    base_url: &str,
    method: &str,
    path: &str,
    bearer_token: Option<&str>,
    json_body: Option<&serde_json::Value>,
) -> RawHttpResponse {
    let host_port = base_url
        .strip_prefix("http://")
        .expect("base_url must start with http://");
    let mut stream = TcpStream::connect(host_port)
        .await
        .expect("connect to embedded TCP server");
    let body_bytes = match json_body {
        Some(val) => serde_json::to_vec(val).expect("serialize JSON request body"),
        None => Vec::new(),
    };

    let mut request = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body_bytes.len()
    );
    if let Some(tok) = bearer_token {
        write!(request, "Authorization: Bearer {tok}\r\n").expect("write Authorization header");
    }
    request.push_str("\r\n");

    stream
        .write_all(request.as_bytes())
        .await
        .expect("write HTTP request headers");
    if !body_bytes.is_empty() {
        stream
            .write_all(&body_bytes)
            .await
            .expect("write HTTP request body");
    }
    stream.flush().await.expect("flush request");

    let mut reader = tokio::io::BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .await
        .expect("read status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("HTTP status code token")
        .parse()
        .expect("valid HTTP status code");

    let mut headers = HashMap::new();
    let mut content_length = None;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).await.expect("read header line");
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_owned();
            if key == "content-length" {
                content_length = val.parse::<usize>().ok();
            } else if key == "transfer-encoding" && val.contains("chunked") {
                is_chunked = true;
            }
            headers.insert(key, val);
        }
    }

    let is_sse = headers
        .get("content-type")
        .is_some_and(|ct| ct.contains("text/event-stream"));

    let mut body = String::new();
    if is_sse {
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).await.expect("read SSE line");
            if n == 0 {
                break;
            }
            let is_done = line.contains("[DONE]")
                || line.contains("message_stop")
                || line.contains("\"type\":\"message_stop\"");
            body.push_str(&line);
            if is_done {
                break;
            }
        }
    } else if is_chunked {
        loop {
            let mut size_line = String::new();
            reader
                .read_line(&mut size_line)
                .await
                .expect("read chunk size line");
            let size_str = size_line.trim();
            if size_str.is_empty() {
                continue;
            }
            let chunk_size = usize::from_str_radix(size_str, 16).expect("parse chunk size");
            if chunk_size == 0 {
                break;
            }
            let mut chunk_buf = vec![0u8; chunk_size];
            reader
                .read_exact(&mut chunk_buf)
                .await
                .expect("read chunk data");
            body.push_str(&String::from_utf8_lossy(&chunk_buf));
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf).await.expect("read chunk crlf");
        }
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .await
            .expect("read content-length body");
        body = String::from_utf8_lossy(&buf).into_owned();
    } else {
        reader
            .read_to_string(&mut body)
            .await
            .expect("read remaining body");
    }

    RawHttpResponse {
        status,
        headers,
        body,
    }
}

fn build_test_bpe_tokenizer() -> Arc<dyn Tokenizer> {
    let byte_map = flm_tokenizer::bpe_constants::bytes_to_unicode();
    let mut vocab = HashMap::new();
    for b in 0_u8..=255 {
        let ch = byte_map.get(usize::from(b)).copied().unwrap_or('?');
        vocab.insert(ch.to_string(), u32::from(b));
    }
    let h_id = u32::from(b'H');
    let i_id = u32::from(b'i');
    let merged_hi_id = 256u32;
    vocab.insert("Hi".to_owned(), merged_hi_id);
    let mut merges = HashMap::new();
    merges.insert((h_id, i_id), (merged_hi_id, 0u32));
    let tok = BpeTokenizer::from_vocab_and_merges(vocab, merges, None, None, None);
    Arc::new(tok)
}

#[test]
fn test_real_bpe_tokenizer_encode_decode_and_fallback() {
    let bpe_tok = build_test_bpe_tokenizer();
    let adapter_with_bpe = AppServeBackendAdapter::new(
        Arc::new(flm_chat::HeadlessNoopBackend::new()),
        "qwen3-4b".to_owned(),
        MountedModelMetadata {
            chat_template_style: Some(ChatTemplateStyle::ChatMl),
            model_descriptor: ModelDescriptor::unknown(),
            tokenizer: Some(bpe_tok),
        },
    );

    let encoded = adapter_with_bpe
        .encode("Hi", false)
        .expect("BPE encode should succeed");
    assert_eq!(
        encoded,
        vec![256],
        "BPE merge H+i must produce merged token ID 256"
    );
    let decoded = adapter_with_bpe
        .decode(&encoded)
        .expect("BPE decode should succeed");
    assert_eq!(decoded, "Hi");

    let adapter_fallback = AppServeBackendAdapter::new(
        Arc::new(flm_chat::HeadlessNoopBackend::new()),
        "fallback-model".to_owned(),
        MountedModelMetadata {
            chat_template_style: Some(ChatTemplateStyle::ChatMl),
            model_descriptor: ModelDescriptor::unknown(),
            tokenizer: None,
        },
    );
    let fallback_ids = adapter_fallback
        .encode("Hi", false)
        .expect("byte fallback encode");
    assert_eq!(fallback_ids, vec![u32::from(b'H'), u32::from(b'i')]);
    let fallback_text = adapter_fallback
        .decode(&fallback_ids)
        .expect("byte fallback decode");
    assert_eq!(fallback_text, "Hi");
}

#[test]
fn test_lan_and_tailscale_advertised_urls_and_env_snippets() {
    let interfaces = vec![
        ("lo".to_owned(), IpAddr::V4(Ipv4Addr::LOCALHOST)),
        (
            "wlan0".to_owned(),
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 42)),
        ),
        (
            "tun0".to_owned(),
            IpAddr::V4(Ipv4Addr::new(100, 101, 102, 103)),
        ),
        (
            "wlan0".to_owned(),
            IpAddr::V6(Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, 0x1)),
        ),
    ];

    let lan_urls = build_advertised_urls_for_interfaces("0.0.0.0", 8080, &interfaces);
    // Ordered by interface priority (Wi-Fi IPv4 -> Wi-Fi IPv6 -> tunnel) per L106.I.1.
    assert_eq!(
        lan_urls,
        vec![
            "http://127.0.0.1:8080".to_owned(),
            "http://192.168.1.42:8080".to_owned(),
            "http://[fd00::1]:8080".to_owned(),
            "http://100.101.102.103:8080".to_owned(),
        ]
    );

    let snippets = build_connection_env_snippets(&lan_urls[1], "flm_sk_test123");
    assert_eq!(snippets.len(), 4);
    assert!(snippets[0].contains("ANTHROPIC_BASE_URL=\"http://192.168.1.42:8080\""));
    assert!(snippets[0].contains("ANTHROPIC_API_KEY=\"flm_sk_test123\""));
    assert!(snippets[1].contains("OPENAI_BASE_URL=\"http://192.168.1.42:8080/v1\""));
    assert!(snippets[2].contains("OLLAMA_HOST=\"http://192.168.1.42:8080\""));
    assert!(
        snippets[3]
            .contains("claude mcp add --transport http ferrislm \"http://192.168.1.42:8080/mcp\"")
    );
}

#[test]
fn test_mobile_admission_policy_clamping_and_503_rejection() {
    let policy = EmbeddedServerMobilePolicyDto::default();

    // Nominal state -> Admitted with full speculative depth
    let nominal = MobileDeviceTelemetryDto {
        thermal_status: 1,
        battery_percent: 80,
        is_plugged_in: false,
        requested_speculative_depth: 4,
    };
    assert_eq!(
        evaluate_mobile_admission_policy(&policy, &nominal),
        MobileAdmissionDecision {
            allow_request: true,
            effective_speculative_depth: 4,
            http_status: 200,
            retry_after_seconds: None,
            reason: None,
        }
    );

    // Severe thermal state (4) -> Clamps speculative depth to N = 0
    let severe = MobileDeviceTelemetryDto {
        thermal_status: 4,
        battery_percent: 80,
        is_plugged_in: true,
        requested_speculative_depth: 4,
    };
    let severe_decision = evaluate_mobile_admission_policy(&policy, &severe);
    assert!(severe_decision.allow_request);
    assert_eq!(severe_decision.effective_speculative_depth, 0);
    assert_eq!(severe_decision.http_status, 200);

    // Critical thermal state (5) -> Rejects with 503 Service Unavailable & Retry-After: 30
    let critical = MobileDeviceTelemetryDto {
        thermal_status: 5,
        battery_percent: 95,
        is_plugged_in: true,
        requested_speculative_depth: 4,
    };
    let critical_decision = evaluate_mobile_admission_policy(&policy, &critical);
    assert!(!critical_decision.allow_request);
    assert_eq!(critical_decision.http_status, 503);
    assert_eq!(critical_decision.retry_after_seconds, Some(30));

    // Unplugged battery < 15% -> Rejects with 503 Service Unavailable & Retry-After: 30
    let low_battery = MobileDeviceTelemetryDto {
        thermal_status: 1,
        battery_percent: 12,
        is_plugged_in: false,
        requested_speculative_depth: 4,
    };
    let low_battery_decision = evaluate_mobile_admission_policy(&policy, &low_battery);
    assert!(!low_battery_decision.allow_request);
    assert_eq!(low_battery_decision.http_status, 503);
    assert_eq!(low_battery_decision.retry_after_seconds, Some(30));
}

const MOCK_BACKEND_MAX_CONTEXT_TOKENS: u32 = 8192;

#[derive(Debug)]
struct MockStreamingHandle {
    events: Vec<flm_agent::TokenEvent>,
    idx: usize,
}

impl flm_agent::GenerationHandle for MockStreamingHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        let ev = if self.idx < self.events.len() {
            let item = self.events.get(self.idx).cloned();
            self.idx = self.idx.saturating_add(1);
            item
        } else {
            None
        };
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.idx = self.events.len();
    }
}

#[derive(Debug)]
struct MockReasonerBackend {
    caps: flm_agent::BackendCaps,
}

impl MockReasonerBackend {
    fn new() -> Self {
        Self {
            caps: flm_agent::BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: flm_agent::TokenCount::new(MOCK_BACKEND_MAX_CONTEXT_TOKENS),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
        }
    }
}

impl flm_agent::InferenceBackend for MockReasonerBackend {
    fn caps(&self) -> &flm_agent::BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: flm_agent::GenerateRequest) -> flm_agent::GenerateFuture<'_> {
        Box::pin(async move {
            let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(MockStreamingHandle {
                events: vec![
                    flm_agent::TokenEvent::Reasoning("Looking up Zurich weather".to_owned()),
                    flm_agent::TokenEvent::Content(
                        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Zurich\"}}\n</tool_call>".to_owned(),
                    ),
                    flm_agent::TokenEvent::Finish,
                ],
                idx: 0,
            });
            Ok(handle)
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_embedded_server_reasoning_tools_uds_and_mobile_policy_e2e() {
    let mock_backend: Arc<dyn flm_agent::InferenceBackend> = Arc::new(MockReasonerBackend::new());
    flm_ffi::set_custom_backend(Arc::clone(&mock_backend));
    set_embedded_server_mobile_policy(EmbeddedServerMobilePolicyDto::default());
    let initial_decision =
        update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto::default());
    assert!(initial_decision.allow_request);

    // 1. Verify adapter-level stream forwarding (Gate R: 0 dropped reasoning or tool events)
    let adapter = AppServeBackendAdapter::new(
        mock_backend,
        "qwen3-4b".to_owned(),
        MountedModelMetadata {
            chat_template_style: Some(ChatTemplateStyle::ChatMl),
            model_descriptor: ModelDescriptor::unknown(),
            tokenizer: Some(build_test_bpe_tokenizer()),
        },
    );
    let tools = vec![ToolSpec::new(
        "get_weather",
        "Get weather for a location",
        serde_json::json!({
            "type": "object",
            "properties": { "location": { "type": "string" } },
            "required": ["location"]
        }),
    )];
    let prompt_plan = flm_tokenizer::PromptPlan::from_tokens(Vec::new());
    let mut combined_stream_text = String::new();
    let mut cb = |tok_str: &str, _id: u32| {
        combined_stream_text.push_str(tok_str);
        Ok(true)
    };
    let prompt_with_thinking = "<|im_start|>system\n<tools>\n[{\"name\":\"get_weather\",\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\"}}]\n</tools><|im_end|>\n<|im_start|>user\nWhat is the weather in Zurich?<|im_end|>\n<|im_start|>assistant\n<think>\n";
    adapter
        .generate_stream_with_tools(
            prompt_with_thinking,
            &flm_serve::StreamGenerationOptions {
                prompt_plan: &prompt_plan,
                config: None,
                max_tokens: Some(64),
                seed: None,
                greedy: true,
                tools: &tools,
                tool_choice: Some("auto"),
                session_id: None,
            },
            &mut cb,
        )
        .expect("stream with tools");

    assert!(
        combined_stream_text.contains("<think>") && combined_stream_text.contains("</think>"),
        "Gate R: Reasoning must be wrapped in <think>...</think> without dropping events: {combined_stream_text}"
    );
    assert!(
        combined_stream_text.contains("<tool_call>")
            && combined_stream_text.contains("get_weather"),
        "Gate R: Tool call must be emitted in stream without dropping events: {combined_stream_text}"
    );

    // 2. Start the embedded server with a minted NamedApiKey and Unix Domain Socket
    let minted_key =
        generate_named_api_key("claude-code".to_owned(), 42).expect("generate named API key");
    let sock_path = std::env::temp_dir().join(format!("flm-test-l106-{}.sock", std::process::id()));
    let status = start_embedded_server(EmbeddedServerConfigDto {
        host: "127.0.0.1".to_owned(),
        port: 0,
        enable_unix_socket: cfg!(unix),
        unix_socket_path: Some(sock_path.to_string_lossy().into_owned()),
        unix_socket_trust_local_user: true,
        named_api_key_specs: vec![format!(
            "{}:rpm=120;tpm=200000;budget=500000",
            minted_key.spec
        )],
        cors_origins: Vec::new(),
        model_id: Some("qwen3-4b".to_owned()),
    })
    .await
    .expect("start_embedded_server should succeed");

    assert!(status.running);
    let base_url = status
        .tcp_base_url
        .clone()
        .expect("tcp_base_url must be present");

    // 3. Unauthenticated TCP request must return 401 Unauthorized
    let unauth_resp = send_tcp_http_request(
        &base_url,
        "POST",
        "/v1/messages",
        None,
        Some(&serde_json::json!({
            "model": "qwen3-4b",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Hello"}]
        })),
    )
    .await;
    assert_eq!(unauth_resp.status, 401);

    // 4. Anthropic POST /v1/messages (non-streaming + streaming) with thinking & tools
    let anthropic_req = serde_json::json!({
        "model": "qwen3-4b",
        "max_tokens": 128,
        "thinking": { "type": "enabled", "budget_tokens": 64 },
        "tools": [{
            "name": "get_weather",
            "description": "Lookup city weather",
            "input_schema": {
                "type": "object",
                "properties": { "location": { "type": "string" } },
                "required": ["location"]
            }
        }],
        "messages": [{"role": "user", "content": "Check weather in Zurich"}]
    });

    let anthropic_resp = send_tcp_http_request(
        &base_url,
        "POST",
        "/v1/messages",
        Some(&minted_key.secret),
        Some(&anthropic_req),
    )
    .await;
    assert_eq!(anthropic_resp.status, 200);
    let anthropic_json: serde_json::Value =
        serde_json::from_str(&anthropic_resp.body).expect("anthropic json");
    assert_eq!(anthropic_json["stop_reason"], "tool_use");
    let content_blocks = anthropic_json["content"].as_array().expect("content array");
    assert!(
        content_blocks
            .iter()
            .any(|b| b["type"] == "thinking"
                && b["thinking"].as_str().is_some_and(|s| !s.is_empty())),
        "Anthropic /v1/messages must include non-empty thinking block: {anthropic_json}"
    );
    assert!(
        content_blocks
            .iter()
            .any(|b| b["type"] == "tool_use" && b["name"] == "get_weather"),
        "Anthropic /v1/messages must include tool_use block for get_weather: {anthropic_json}"
    );

    // Anthropic streaming SSE
    let mut anthropic_stream_req = anthropic_req.clone();
    anthropic_stream_req["stream"] = serde_json::json!(true);
    let anthropic_sse_resp = send_tcp_http_request(
        &base_url,
        "POST",
        "/v1/messages",
        Some(&minted_key.secret),
        Some(&anthropic_stream_req),
    )
    .await;
    assert_eq!(anthropic_sse_resp.status, 200);
    assert!(
        anthropic_sse_resp.body.contains("thinking_delta"),
        "Anthropic SSE stream must emit thinking_delta: {}",
        anthropic_sse_resp.body
    );
    assert!(
        anthropic_sse_resp.body.contains("input_json_delta")
            && anthropic_sse_resp.body.contains("get_weather"),
        "Anthropic SSE stream must emit tool_use + input_json_delta: {}",
        anthropic_sse_resp.body
    );

    verify_openai_ollama_uds_and_mobile_policy(
        &base_url,
        &minted_key.secret,
        &sock_path,
        &anthropic_req,
    )
    .await;
}

async fn verify_openai_ollama_uds_and_mobile_policy(
    base_url: &str,
    bearer_secret: &str,
    sock_path: &Path,
    anthropic_req: &serde_json::Value,
) {
    // 5. OpenAI POST /v1/chat/completions (non-streaming + streaming) with reasoning_content & tool_calls
    let openai_req = serde_json::json!({
        "model": "qwen3-4b",
        "enable_thinking": true,
        "messages": [{"role": "user", "content": "Check weather in Zurich"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Lookup city weather",
                "parameters": {
                    "type": "object",
                    "properties": { "location": { "type": "string" } }
                }
            }
        }],
        "tool_choice": "auto"
    });

    let openai_resp = send_tcp_http_request(
        base_url,
        "POST",
        "/v1/chat/completions",
        Some(bearer_secret),
        Some(&openai_req),
    )
    .await;
    assert_eq!(openai_resp.status, 200);
    let openai_json: serde_json::Value =
        serde_json::from_str(&openai_resp.body).expect("openai json");
    assert_eq!(openai_json["choices"][0]["finish_reason"], "tool_calls");
    assert!(
        openai_json["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "OpenAI /v1/chat/completions must include reasoning_content: {openai_json}"
    );
    assert_eq!(
        openai_json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );

    // OpenAI streaming SSE
    let mut openai_stream_req = openai_req.clone();
    openai_stream_req["stream"] = serde_json::json!(true);
    let openai_sse_resp = send_tcp_http_request(
        base_url,
        "POST",
        "/v1/chat/completions",
        Some(bearer_secret),
        Some(&openai_stream_req),
    )
    .await;
    assert_eq!(openai_sse_resp.status, 200);
    assert!(
        openai_sse_resp.body.contains("\"reasoning_content\""),
        "OpenAI SSE stream must emit delta.reasoning_content: {}",
        openai_sse_resp.body
    );
    assert!(
        openai_sse_resp.body.contains("\"tool_calls\"")
            && openai_sse_resp.body.contains("get_weather"),
        "OpenAI SSE stream must emit delta.tool_calls: {}",
        openai_sse_resp.body
    );

    // 6. Ollama POST /api/chat (non-streaming + streaming) with think: true & tools
    let ollama_req = serde_json::json!({
        "model": "qwen3-4b",
        "think": true,
        "stream": false,
        "messages": [{"role": "user", "content": "Check weather in Zurich"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Lookup city weather",
                "parameters": {
                    "type": "object",
                    "properties": { "location": { "type": "string" } }
                }
            }
        }]
    });
    let ollama_resp = send_tcp_http_request(
        base_url,
        "POST",
        "/api/chat",
        Some(bearer_secret),
        Some(&ollama_req),
    )
    .await;
    assert_eq!(ollama_resp.status, 200);
    let ollama_json: serde_json::Value =
        serde_json::from_str(&ollama_resp.body).expect("ollama json");
    assert!(
        ollama_json["message"]["thinking"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "Ollama /api/chat must include message.thinking: {ollama_json}"
    );
    assert_eq!(
        ollama_json["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );

    // 7. Unix Domain Socket (TrustLocalUser) request without Authorization header
    #[cfg(unix)]
    {
        let mut uds_stream = UnixStream::connect(sock_path)
            .await
            .expect("connect to UDS flm.sock");
        let raw_http_req = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        uds_stream
            .write_all(raw_http_req.as_bytes())
            .await
            .expect("write UDS request");
        uds_stream.flush().await.expect("flush UDS request");
        let mut chunk = [0u8; 1024];
        let n = uds_stream
            .read(&mut chunk)
            .await
            .expect("read UDS response");
        let uds_resp_str = String::from_utf8_lossy(&chunk[..n]);
        assert!(
            uds_resp_str.contains("200 OK") && uds_resp_str.contains("\"status\":\"ok\""),
            "UDS TrustLocalUser request must succeed without Bearer token: {uds_resp_str}"
        );
    }

    // 8. ThermalState::Severe (4) -> Clamps speculative depth to N = 0 (x-flm-speculative-depth: 0)
    let severe_decision = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto {
        thermal_status: 4,
        battery_percent: 75,
        is_plugged_in: false,
        requested_speculative_depth: 4,
    });
    assert!(severe_decision.allow_request);
    assert_eq!(severe_decision.effective_speculative_depth, 0);
    let severe_resp =
        send_tcp_http_request(base_url, "GET", "/health", Some(bearer_secret), None).await;
    assert_eq!(severe_resp.status, 200);
    assert_eq!(
        severe_resp
            .headers
            .get("x-flm-speculative-depth")
            .map(String::as_str),
        Some("0"),
        "ThermalState::Severe must clamp speculative depth to 0"
    );

    // 9. ThermalState::Critical (5) -> Rejects with 503 Service Unavailable and Retry-After: 30
    let critical_decision = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto {
        thermal_status: 5,
        battery_percent: 75,
        is_plugged_in: true,
        requested_speculative_depth: 4,
    });
    assert!(!critical_decision.allow_request);
    assert_eq!(critical_decision.http_status, 503);
    assert_eq!(critical_decision.retry_after_seconds, Some(30));
    let critical_resp = send_tcp_http_request(
        base_url,
        "POST",
        "/v1/messages",
        Some(bearer_secret),
        Some(anthropic_req),
    )
    .await;
    assert_eq!(critical_resp.status, 503);
    assert_eq!(
        critical_resp.headers.get("retry-after").map(String::as_str),
        Some("30")
    );

    // 10. Reset telemetry and stop embedded server -> verify UDS socket file is deleted
    let reset_decision =
        update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto::default());
    assert!(reset_decision.allow_request);
    let stopped_status = stop_embedded_server().expect("stop_embedded_server should succeed");
    assert!(!stopped_status.running);
    assert!(!get_embedded_server_status().expect("status").running);
    assert!(
        !sock_path.exists(),
        "stop_embedded_server must clean up and delete the Unix Domain Socket file"
    );
}
