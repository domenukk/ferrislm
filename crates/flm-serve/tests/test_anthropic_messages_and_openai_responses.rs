// verification-level: V5
//! Integration tests for `L106.C.1`: Anthropic `/v1/messages`, `OpenAI` `/v1/responses`
//! (`Content-Encoding: zstd`, monotonic `sequence_number`, `/v1/responses/compact`), and
//! `encoding_format: "base64"` on `/v1/embeddings`.
//!
//! Memory footprint: Peak RSS < 50 MB (in-process mock backend + loopback HTTP server).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    sync::Arc,
    time::Duration,
};

use base64::prelude::*;
use flm_common::GenerationConfig;
use flm_serve::{
    ServeConfig,
    api::responses::zstd_compress_frame,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    build_router,
    state::AppState,
};

#[derive(Debug)]
struct ReasoningAndToolMockBackend;

impl InferenceBackend for ReasoningAndToolMockBackend {
    fn model_name(&self) -> &'static str {
        "claude-responses-mock"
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
        let count = u32::try_from(text.split_whitespace().count().max(1)).unwrap_or(1);
        Ok((0..count).collect())
    }

    fn decode(&self, ids: &[u32]) -> Result<String, String> {
        Ok(format!("tok_{}", ids.len()))
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _cfg: Option<&GenerationConfig>,
        _max_new_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let chunks = [
            "<think>",
            "Analyzing weather ",
            "tool parameters.",
            "</think>",
            "Checking live weather forecast...",
            "<tool_call>{\"name\":\"weather__get_forecast\",\"arguments\":{\"city\":\"Zurich\"}}</tool_call>",
        ];
        let mut full = String::new();
        for (idx, chunk) in chunks.iter().enumerate() {
            full.push_str(chunk);
            let id = u32::try_from(idx).map_err(|err| format!("token index overflow: {err}"))?;
            if !callback(chunk, id)? {
                break;
            }
        }
        Ok(full)
    }
}

struct TestServer {
    port: u16,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl TestServer {
    fn start() -> Result<Self, Box<dyn std::error::Error>> {
        let backend: Arc<dyn InferenceBackend> = Arc::new(ReasoningAndToolMockBackend);
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            insecure_no_auth: true,
            default_max_tokens: 128,
            max_tokens_cap: 512,
            ..ServeConfig::default()
        };
        let state = Arc::new(AppState::new(backend, config));
        let router = build_router(state);

        let std_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        std_listener.set_nonblocking(true)?;
        let port = std_listener.local_addr()?.port();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();

        let join = std::thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
            {
                Ok(r) => r,
                Err(e) => panic!("runtime build failed: {e}"),
            };
            rt.block_on(async move {
                let listener = match tokio::net::TcpListener::from_std(std_listener) {
                    Ok(l) => l,
                    Err(e) => panic!("listener failed: {e}"),
                };
                let fut = axum::serve(listener, router).with_graceful_shutdown(async move {
                    if shutdown_rx.await.is_err() {
                        // closed
                    }
                });
                if let Err(e) = fut.await {
                    panic!("serve failed: {e}");
                }
            });
        });

        Ok(Self {
            port,
            shutdown_tx: Some(shutdown_tx),
            join: Some(join),
        })
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take()
            && tx.send(()).is_err()
        {
            // closed
        }
        if let Some(j) = self.join.take()
            && j.join().is_err()
        {
            // finished
        }
    }
}

fn send_http_bytes(
    port: u16,
    head: &str,
    body_bytes: &[u8],
) -> Result<(u16, String), Box<dyn std::error::Error>> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(head.as_bytes())?;
    stream.write_all(body_bytes)?;

    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if let Some(s) = buf.get(..n) {
                    raw.extend_from_slice(s);
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                break;
            }
            Err(e) => return Err(Box::new(e)),
        }
    }
    let text = String::from_utf8_lossy(&raw).into_owned();
    let sep = text.find("\r\n\r\n").ok_or("missing header separator")?;
    let headers = text.get(..sep).unwrap_or("");
    let body = text.get(sep.saturating_add(4)..).unwrap_or("").to_owned();
    let status = headers
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .ok_or("missing HTTP status")?
        .parse::<u16>()?;
    Ok((status, body))
}

#[test]
fn test_anthropic_v1_messages_sse_lifecycle() -> Result<(), Box<dyn std::error::Error>> {
    let server = TestServer::start()?;

    let payload = serde_json::json!({
        "model": "claude-responses-mock",
        "max_tokens": 256,
        "stream": true,
        "thinking": {
            "type": "enabled",
            "budget_tokens": 1024
        },
        "tools": [{
            "name": "weather__get_forecast",
            "description": "Get city forecast",
            "input_schema": {
                "type": "object",
                "properties": { "city": { "type": "string" } }
            }
        }],
        "messages": [
            { "role": "user", "content": "What is the weather in Zurich?" }
        ]
    })
    .to_string();

    let head = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        server.port,
        payload.len()
    );
    let (status, body) = send_http_bytes(server.port, &head, payload.as_bytes())?;
    assert_eq!(status, 200, "POST /v1/messages failed: {body}");

    let mut events_order: Vec<String> = Vec::new();
    let mut stop_reason = String::new();
    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(data_str) = trimmed.strip_prefix("data: ") {
            let val: serde_json::Value = serde_json::from_str(data_str)?;
            let ev_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match ev_type {
                "message_start" => events_order.push("message_start".to_owned()),
                "content_block_start" => {
                    let block_type = val
                        .get("content_block")
                        .and_then(|b| b.get("type"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    events_order.push(format!("content_block_start ({block_type})"));
                }
                "content_block_delta" => {
                    let delta_type = val
                        .get("delta")
                        .and_then(|d| d.get("type"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if events_order.last().map(String::as_str) != Some(delta_type) {
                        events_order.push(delta_type.to_owned());
                    }
                }
                "content_block_stop" => events_order.push("content_block_stop".to_owned()),
                "message_delta" => {
                    let sr = val
                        .get("delta")
                        .and_then(|d| d.get("stop_reason"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    stop_reason = sr.to_owned();
                    events_order.push(format!("message_delta (stop_reason: \"{sr}\")"));
                }
                "message_stop" => events_order.push("message_stop".to_owned()),
                _ => {}
            }
        }
    }

    assert_eq!(stop_reason, "tool_use");
    let expected = vec![
        "message_start".to_owned(),
        "content_block_start (thinking)".to_owned(),
        "thinking_delta".to_owned(),
        "signature_delta".to_owned(),
        "content_block_stop".to_owned(),
        "content_block_start (text)".to_owned(),
        "text_delta".to_owned(),
        "content_block_stop".to_owned(),
        "content_block_start (tool_use)".to_owned(),
        "input_json_delta".to_owned(),
        "content_block_stop".to_owned(),
        "message_delta (stop_reason: \"tool_use\")".to_owned(),
        "message_stop".to_owned(),
    ];
    assert_eq!(events_order, expected);

    // Non-streaming round-trip
    let non_stream_payload = serde_json::json!({
        "model": "claude-responses-mock",
        "max_tokens": 256,
        "stream": false,
        "thinking": {
            "type": "enabled",
            "budget_tokens": 1024
        },
        "tools": [{
            "name": "weather__get_forecast",
            "description": "Get city forecast",
            "input_schema": {
                "type": "object",
                "properties": { "city": { "type": "string" } }
            }
        }],
        "messages": [
            { "role": "user", "content": "What is the weather in Zurich?" }
        ]
    })
    .to_string();

    let ns_head = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        server.port,
        non_stream_payload.len()
    );
    let (ns_status, ns_body) =
        send_http_bytes(server.port, &ns_head, non_stream_payload.as_bytes())?;
    assert_eq!(
        ns_status, 200,
        "POST /v1/messages non-streaming failed: {ns_body}"
    );
    let ns_val: serde_json::Value = serde_json::from_str(&ns_body)?;
    assert_eq!(
        ns_val.get("stop_reason").and_then(|v| v.as_str()),
        Some("tool_use")
    );
    let content_arr = ns_val
        .get("content")
        .and_then(|v| v.as_array())
        .ok_or("missing content array")?;
    assert_eq!(content_arr.len(), 3);
    assert_eq!(
        content_arr
            .first()
            .and_then(|b| b.get("type"))
            .and_then(|v| v.as_str()),
        Some("thinking")
    );
    assert_eq!(
        content_arr
            .get(1)
            .and_then(|b| b.get("type"))
            .and_then(|v| v.as_str()),
        Some("text")
    );
    assert_eq!(
        content_arr
            .get(2)
            .and_then(|b| b.get("type"))
            .and_then(|v| v.as_str()),
        Some("tool_use")
    );

    Ok(())
}

#[test]
fn test_openai_v1_responses_zstd_and_embeddings_base64() -> Result<(), Box<dyn std::error::Error>> {
    let server = TestServer::start()?;

    // 2. POST /v1/responses with Content-Encoding: zstd, reasoning: {"effort": "high"}, and namespaced tool
    let resp_json = serde_json::json!({
        "model": "claude-responses-mock",
        "stream": true,
        "reasoning": { "effort": "high" },
        "tools": [{
            "type": "function",
            "namespace": "weather",
            "name": "get_forecast",
            "description": "Get forecast",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } }
            }
        }],
        "input": "Check weather in Zurich"
    })
    .to_string();

    let compressed = zstd_compress_frame(resp_json.as_bytes());
    let head = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Encoding: zstd\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        server.port,
        compressed.len()
    );
    let (status, body) = send_http_bytes(server.port, &head, &compressed)?;
    assert_eq!(status, 200, "POST /v1/responses zstd failed: {body}");

    let mut seq_nums: Vec<u64> = Vec::new();
    let mut seen_types: Vec<String> = Vec::new();
    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(data_str) = trimmed.strip_prefix("data: ") {
            if data_str == "[DONE]" {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(data_str)?;
            if let Some(seq) = val
                .get("sequence_number")
                .and_then(serde_json::Value::as_u64)
            {
                seq_nums.push(seq);
            }
            if let Some(t) = val.get("type").and_then(|v| v.as_str()) {
                seen_types.push(t.to_owned());
            }
        }
    }
    assert!(
        !seq_nums.is_empty(),
        "Must emit SSE events with sequence_number"
    );
    for window in seq_nums.windows(2) {
        let prev = match window.first() {
            Some(&v) => v,
            None => 0,
        };
        let next = match window.get(1) {
            Some(&v) => v,
            None => 0,
        };
        assert!(
            next > prev,
            "sequence_number must strictly increase: {prev} -> {next}"
        );
    }
    assert!(seen_types.iter().any(|t| t == "response.created"));
    assert!(
        seen_types
            .iter()
            .any(|t| t == "response.reasoning_summary_text.delta")
    );
    assert!(seen_types.iter().any(|t| t == "response.output_text.delta"));
    assert!(
        seen_types
            .iter()
            .any(|t| t == "response.function_call_arguments.delta")
    );
    assert!(seen_types.iter().any(|t| t == "response.completed"));

    // Also verify POST /v1/responses/compact with Content-Encoding: zstd
    let compact_payload = serde_json::json!({
        "model": "claude-responses-mock",
        "input": ["Hello", "World"]
    })
    .to_string();
    let compact_compressed = zstd_compress_frame(compact_payload.as_bytes());
    let compact_head = format!(
        "POST /v1/responses/compact HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Encoding: zstd\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        server.port,
        compact_compressed.len()
    );
    let (compact_status, compact_body) =
        send_http_bytes(server.port, &compact_head, &compact_compressed)?;
    assert_eq!(
        compact_status, 200,
        "POST /v1/responses/compact failed: {compact_body}"
    );
    let compact_val: serde_json::Value = serde_json::from_str(&compact_body)?;
    assert_eq!(
        compact_val.get("object").and_then(|v| v.as_str()),
        Some("response.compaction")
    );

    verify_embeddings_base64_and_chat_completions_reasoning(server.port)
}

fn verify_embeddings_base64_and_chat_completions_reasoning(
    port: u16,
) -> Result<(), Box<dyn std::error::Error>> {
    // 3. POST /v1/embeddings with encoding_format: "float" vs "base64"
    let emb_float_req = serde_json::json!({
        "model": "claude-responses-mock",
        "input": "ferrisLM base64 embedding test",
        "encoding_format": "float"
    })
    .to_string();
    let emb_float_head = format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        emb_float_req.len()
    );
    let (float_status, float_body) =
        send_http_bytes(port, &emb_float_head, emb_float_req.as_bytes())?;
    assert_eq!(float_status, 200, "float embeddings failed: {float_body}");
    let float_json: serde_json::Value = serde_json::from_str(&float_body)?;
    let float_vec: Vec<f32> = serde_json::from_value(
        float_json
            .get("data")
            .and_then(|d| d.get(0))
            .and_then(|d| d.get("embedding"))
            .ok_or("missing float embedding array")?
            .clone(),
    )
    .map_err(|e| format!("decode float embedding failed: {e}"))?;

    let emb_b64_req = serde_json::json!({
        "model": "claude-responses-mock",
        "input": "ferrisLM base64 embedding test",
        "encoding_format": "base64"
    })
    .to_string();
    let emb_b64_head = format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        emb_b64_req.len()
    );
    let (base64_status, base64_body) =
        send_http_bytes(port, &emb_b64_head, emb_b64_req.as_bytes())?;
    assert_eq!(
        base64_status, 200,
        "base64 embeddings failed: {base64_body}"
    );
    let base64_json: serde_json::Value = serde_json::from_str(&base64_body)?;
    let b64_str = base64_json
        .get("data")
        .and_then(|d| d.get(0))
        .and_then(|d| d.get("embedding"))
        .and_then(|e| e.as_str())
        .ok_or("expected base64 string in embedding")?;

    let decoded_bytes = BASE64_STANDARD.decode(b64_str)?;
    let mut decoded_floats = Vec::with_capacity(decoded_bytes.len() >> 2);
    for chunk in decoded_bytes.as_chunks::<4>().0 {
        let arr: [u8; 4] = [
            match chunk.first() {
                Some(&v) => v,
                None => 0,
            },
            match chunk.get(1) {
                Some(&v) => v,
                None => 0,
            },
            match chunk.get(2) {
                Some(&v) => v,
                None => 0,
            },
            match chunk.get(3) {
                Some(&v) => v,
                None => 0,
            },
        ];
        decoded_floats.push(f32::from_le_bytes(arr));
    }
    assert_eq!(float_vec.len(), decoded_floats.len());
    for (a, b) in float_vec.iter().zip(decoded_floats.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "bit-exact f32 mismatch: {a} vs {b}"
        );
    }

    // 4. POST /v1/chat/completions with reasoning_effort: "high"
    let chat_payload = serde_json::json!({
        "model": "claude-responses-mock",
        "reasoning_effort": "high",
        "stream": false,
        "tools": [{
            "type": "function",
            "function": {
                "name": "weather__get_forecast",
                "description": "Get forecast",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } }
                }
            }
        }],
        "messages": [
            { "role": "user", "content": "What is the weather?" }
        ]
    })
    .to_string();

    let chat_head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        chat_payload.len()
    );
    let (chat_status, chat_body) = send_http_bytes(port, &chat_head, chat_payload.as_bytes())?;
    assert_eq!(
        chat_status, 200,
        "POST /v1/chat/completions failed: {chat_body}"
    );
    let chat_val: serde_json::Value = serde_json::from_str(&chat_body)?;
    let choice = chat_val
        .get("choices")
        .and_then(|c| c.get(0))
        .ok_or("missing choice")?;
    let msg = choice.get("message").ok_or("missing message")?;
    assert!(
        msg.get("reasoning_content")
            .and_then(|v| v.as_str())
            .is_some(),
        "reasoning_content must be present in non-streaming chat completion"
    );

    // Streaming POST /v1/chat/completions: verify delta isolation between reasoning and content/tools
    let chat_stream_payload = serde_json::json!({
        "model": "claude-responses-mock",
        "reasoning_effort": "high",
        "stream": true,
        "messages": [
            { "role": "user", "content": "What is the weather?" }
        ]
    })
    .to_string();
    let chat_stream_head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        chat_stream_payload.len()
    );
    let (cs_status, cs_body) =
        send_http_bytes(port, &chat_stream_head, chat_stream_payload.as_bytes())?;
    assert_eq!(
        cs_status, 200,
        "POST /v1/chat/completions stream failed: {cs_body}"
    );
    let mut saw_reasoning_chunk = false;
    let mut saw_content_chunk = false;
    for line in cs_body.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            let chunk_val: serde_json::Value = serde_json::from_str(data)?;
            if let Some(delta) = chunk_val
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("delta"))
            {
                let has_reasoning = delta
                    .get("reasoning_content")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.is_empty());
                let has_content = delta
                    .get("content")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.is_empty());
                let has_tools = delta.get("tool_calls").and_then(|v| v.as_array()).is_some();
                if has_reasoning {
                    saw_reasoning_chunk = true;
                    assert!(
                        !has_content && !has_tools,
                        "reasoning_content chunk must not contain content or tool_calls"
                    );
                }
                if has_content {
                    saw_content_chunk = true;
                    assert!(
                        !has_reasoning,
                        "content chunk must not contain reasoning_content"
                    );
                }
            }
        }
    }
    assert!(saw_reasoning_chunk, "must have seen reasoning chunk");
    assert!(saw_content_chunk, "must have seen content chunk");

    Ok(())
}

#[derive(Debug)]
struct EchoPromptMockBackend;

impl InferenceBackend for EchoPromptMockBackend {
    fn model_name(&self) -> &'static str {
        "echo-chain-mock"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn supports_reasoning(&self) -> bool {
        false
    }

    fn supports_tools(&self) -> bool {
        true
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(8192)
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
        let count = u32::try_from(text.split_whitespace().count().max(1)).unwrap_or(1);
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
        let reply = if prompt.contains("ORBITAL77") && prompt.contains("recall?") {
            "RECALLED:ORBITAL77"
        } else if prompt.contains("ORBITAL77") {
            "STORED:ORBITAL77"
        } else {
            "NO_CHAIN"
        };
        let moved: bool = callback(reply, 1)?;
        tracing::trace!(moved, "EchoPromptMockBackend emitted chunk");
        Ok(reply.to_owned())
    }
}

#[derive(serde::Serialize)]
struct ChainResponsesReq<'a> {
    model: &'a str,
    input: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    previous_response_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
}

#[derive(serde::Deserialize)]
struct ChainResponsesResp {
    id: String,
    output_text: String,
}

#[test]
fn test_openai_responses_previous_response_id_chaining_and_tenant_isolation()
-> Result<(), Box<dyn std::error::Error>> {
    let backend: Arc<dyn InferenceBackend> = Arc::new(EchoPromptMockBackend);
    let config = ServeConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        insecure_no_auth: true,
        default_max_tokens: 64,
        max_tokens_cap: 256,
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(backend, config));
    let app = build_router(state);
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let (addr_tx, addr_rx) = std::sync::mpsc::channel::<SocketAddr>();
    let join = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        rt.block_on(async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            if let Err(err) = addr_tx.send(listener.local_addr().expect("addr")) {
                tracing::debug!(error = %err, "addr receiver dropped");
            }
            if let Err(err) = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    if let Err(err) = shutdown_rx.await {
                        tracing::trace!(error = %err, "shutdown sender dropped");
                    }
                })
                .await
            {
                tracing::debug!(error = %err, "test axum server exited with error");
            }
        });
    });
    let port = addr_rx.recv_timeout(Duration::from_secs(5))?.port();

    // 1. Turn 1 under Tenant A stores ORBITAL77
    let req1 = serde_json::to_string(&ChainResponsesReq {
        model: "echo-chain-mock",
        input: "Secret is ORBITAL77.",
        previous_response_id: None,
        stream: None,
    })?;
    let head1 = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer tenant-alpha\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        req1.len()
    );
    let (st1, body1) = send_http_bytes(port, &head1, req1.as_bytes())?;
    assert_eq!(st1, 200, "turn 1 failed: {body1}");
    let parsed1: ChainResponsesResp = serde_json::from_str(&body1)?;
    assert_eq!(parsed1.output_text, "STORED:ORBITAL77");

    // 2. Turn 2 under Tenant A continues `previous_response_id` and recalls ORBITAL77
    let req2 = serde_json::to_string(&ChainResponsesReq {
        model: "echo-chain-mock",
        input: "What do you recall?",
        previous_response_id: Some(&parsed1.id),
        stream: None,
    })?;
    let head2 = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer tenant-alpha\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        req2.len()
    );
    let (st2, body2) = send_http_bytes(port, &head2, req2.as_bytes())?;
    assert_eq!(st2, 200, "turn 2 failed: {body2}");
    let parsed2: ChainResponsesResp = serde_json::from_str(&body2)?;
    assert_eq!(parsed2.output_text, "RECALLED:ORBITAL77");

    // 3. Tenant B attempting to continue Tenant A's `previous_response_id` MUST get 400 Bad Request
    let head_other_tenant = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer tenant-bravo\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        req2.len()
    );
    let (st_cross, body_cross) = send_http_bytes(port, &head_other_tenant, req2.as_bytes())?;
    assert_eq!(
        st_cross, 400,
        "cross-tenant previous_response_id must fail with 400: {body_cross}"
    );

    // 4. Unknown `previous_response_id` MUST fail loudly with 400 Bad Request
    let req_unknown = serde_json::to_string(&ChainResponsesReq {
        model: "echo-chain-mock",
        input: "What do you recall?",
        previous_response_id: Some("resp_nonexistent_9999"),
        stream: None,
    })?;
    let head_unknown = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer tenant-alpha\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        req_unknown.len()
    );
    let (st_unk, body_unk) = send_http_bytes(port, &head_unknown, req_unknown.as_bytes())?;
    assert_eq!(
        st_unk, 400,
        "unknown previous_response_id must fail with 400: {body_unk}"
    );

    if shutdown_tx.send(()) == Err(()) {
        tracing::trace!("server already shut down");
    }
    if let Err(panic_payload) = join.join() {
        std::panic::resume_unwind(panic_payload);
    }
    Ok(())
}

#[derive(Debug)]
struct PromptCaptureUtf8MockBackend {
    last_prompt: std::sync::Mutex<String>,
    last_add_special: std::sync::atomic::AtomicBool,
}

impl InferenceBackend for PromptCaptureUtf8MockBackend {
    fn model_name(&self) -> &'static str {
        "anthropic-prompt-capture-mock"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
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

    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>, String> {
        self.last_add_special
            .store(add_special, std::sync::atomic::Ordering::Release);
        Ok(vec![1; text.split_whitespace().count().max(1)])
    }

    fn decode(&self, _ids: &[u32]) -> Result<String, String> {
        Ok("ok".to_owned())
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
        match self.last_prompt.lock() {
            Ok(mut slot) => *slot = prompt.to_owned(),
            Err(err) => return Err(format!("mutex poisoned: {err}")),
        }
        // Emit valid ASCII + byte-fallback tokens encoding '✓' (0xE2 0x9C 0x93)
        let chunks = ["OK ", "<0xE2>", "<0x9C>", "<0x93>"];
        for (idx, chunk) in chunks.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|err| format!("token index overflow: {err}"))?;
            if !callback(chunk, id)? {
                break;
            }
        }
        Ok("OK ✓".to_owned())
    }
}

#[test]
fn test_anthropic_v1_messages_skips_empty_tools_block_and_decodes_utf8_bytes()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = Arc::new(PromptCaptureUtf8MockBackend {
        last_prompt: std::sync::Mutex::new(String::new()),
        last_add_special: std::sync::atomic::AtomicBool::new(false),
    });
    let backend_clone = Arc::clone(&backend);
    let backend_trait: Arc<dyn InferenceBackend> = backend_clone;
    let config = ServeConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        insecure_no_auth: true,
        default_max_tokens: 64,
        max_tokens_cap: 128,
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(backend_trait, config));
    let router = build_router(state);
    let std_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    std_listener.set_nonblocking(true)?;
    let port = std_listener.local_addr()?.port();
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();

    let join = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap_or_else(|e| panic!("runtime build failed: {e}"));
        rt.block_on(async move {
            let listener = tokio::net::TcpListener::from_std(std_listener)
                .unwrap_or_else(|e| panic!("listener failed: {e}"));
            if let Err(err) = axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    if shutdown_rx.await.is_err() {
                        // closed
                    }
                })
                .await
            {
                panic!("serve failed: {err}");
            }
        });
    });

    let payload = serde_json::json!({
        "model": "anthropic-prompt-capture-mock",
        "max_tokens": 16,
        "messages": [{ "role": "user", "content": "Say OK" }]
    })
    .to_string();
    let head = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let (status, body) = send_http_bytes(port, &head, payload.as_bytes())?;
    assert_eq!(status, 200, "unexpected status: {body}");
    let parsed: flm_serve::api::anthropic::MessagesResponse = serde_json::from_str(&body)?;
    assert_eq!(
        parsed.content,
        vec![
            flm_serve::api::anthropic::AnthropicResponseContentBlock::Text {
                text: "OK ✓".to_owned(),
            }
        ]
    );
    let captured = match backend.last_prompt.lock() {
        Ok(guard) => guard.clone(),
        Err(err) => return Err(format!("mutex poisoned: {err}").into()),
    };
    assert!(
        !captured.contains("<tools>"),
        "empty tools must not inject <tools> system scaffolding into /v1/messages prompt: {captured}"
    );
    assert!(
        backend
            .last_add_special
            .load(std::sync::atomic::Ordering::Acquire),
        "/v1/messages must encode rendered chat templates with add_special=true so control markers map to special token IDs"
    );

    if shutdown_tx.send(()) == Err(()) {
        tracing::trace!("server already shut down");
    }
    if let Err(panic_payload) = join.join() {
        std::panic::resume_unwind(panic_payload);
    }
    Ok(())
}

#[derive(Debug)]
struct FailingAnthropicStreamBackend;

impl InferenceBackend for FailingAnthropicStreamBackend {
    fn model_name(&self) -> &'static str {
        "anthropic-error-mock"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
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
        Ok(vec![1; text.split_whitespace().count().max(1)])
    }

    fn decode(&self, _ids: &[u32]) -> Result<String, String> {
        Ok(String::new())
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _cfg: Option<&GenerationConfig>,
        _max_new_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        _callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        Err("simulated GPU device lost".to_owned())
    }
}

#[test]
fn test_anthropic_v1_messages_sse_emits_error_event_on_backend_failure()
-> Result<(), Box<dyn std::error::Error>> {
    let backend: Arc<dyn InferenceBackend> = Arc::new(FailingAnthropicStreamBackend);
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let router = build_router(state);
    let std_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    std_listener.set_nonblocking(true)?;
    let port = std_listener.local_addr()?.port();
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();

    let join = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap_or_else(|e| panic!("runtime build failed: {e}"));
        rt.block_on(async move {
            let listener = tokio::net::TcpListener::from_std(std_listener)
                .unwrap_or_else(|e| panic!("listener failed: {e}"));
            if let Err(err) = axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    if shutdown_rx.await.is_err() {
                        // closed
                    }
                })
                .await
            {
                panic!("serve failed: {err}");
            }
        });
    });

    let payload = serde_json::json!({
        "model": "anthropic-error-mock",
        "max_tokens": 16,
        "stream": true,
        "messages": [{ "role": "user", "content": "Hello" }]
    })
    .to_string();
    let head = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let (status, body) = send_http_bytes(port, &head, payload.as_bytes())?;
    assert_eq!(status, 200, "unexpected status: {body}");
    assert!(
        body.contains("event: error") && body.contains("simulated GPU device lost"),
        "expected Anthropic SSE error event on generation failure, got: {body}"
    );
    assert!(
        !body.contains("event: message_stop"),
        "failed Anthropic SSE stream must not emit message_stop: {body}"
    );

    if shutdown_tx.send(()) == Err(()) {
        tracing::trace!("server already shut down");
    }
    if let Err(panic_payload) = join.join() {
        std::panic::resume_unwind(panic_payload);
    }
    Ok(())
}
