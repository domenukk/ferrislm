// verification-level: V5
//! Integration tests for `L106.C.2`: Native Ollama `/api/*` Wire Compatibility
//! (`think`, `tools`, `keep_alive` load/unload sentinels, `/api/show` `capabilities`,
//! `GET /api/ps` streaming-MoE telemetry, `POST /api/embed`, `HEAD /api/tags` +
//! `HEAD /api/version`, and flat `{"error": "..."}` JSON error bodies).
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

use flm_common::GenerationConfig;
use flm_serve::{
    ServeConfig,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    build_router,
    state::AppState,
};

#[derive(Debug)]
struct OllamaParityMockBackend;

impl InferenceBackend for OllamaParityMockBackend {
    fn model_name(&self) -> &'static str {
        "ollama-parity-model"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn supports_reasoning(&self) -> bool {
        true
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn adapter_name(&self) -> String {
        flm_serve::names::MOCK_ADAPTER_NAME.to_owned()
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
            "Checking ",
            "tool schema.",
            "</think>",
            "<tool_call>{\"name\":\"lookup_city\",\"arguments\":{\"name\":\"Bern\"}}</tool_call>",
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

struct ParityServer {
    port: u16,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl ParityServer {
    fn start() -> Result<Self, Box<dyn std::error::Error>> {
        let backend: Arc<dyn InferenceBackend> = Arc::new(OllamaParityMockBackend);
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            insecure_no_auth: true,
            default_max_tokens: 128,
            max_tokens_cap: 4096,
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

impl Drop for ParityServer {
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

fn http_call(port: u16, raw_req: &str) -> Result<(u16, String), Box<dyn std::error::Error>> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.write_all(raw_req.as_bytes())?;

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

fn verify_ps_embed_and_error_endpoints(port: u16) -> Result<(), Box<dyn std::error::Error>> {
    // 4. GET /api/ps -> models[0].size_vram <= models[0].size and models[0].streaming_moe present
    let ps_req =
        format!("GET /api/ps HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    let (ps_status, ps_body) = http_call(port, &ps_req)?;
    assert_eq!(ps_status, 200);
    let ps_json: serde_json::Value = serde_json::from_str(&ps_body)?;
    let model0 = ps_json
        .get("models")
        .and_then(|m| m.get(0))
        .ok_or("missing models[0] in /api/ps")?;
    let size = model0
        .get("size")
        .and_then(serde_json::Value::as_u64)
        .ok_or("missing size")?;
    let size_vram = model0
        .get("size_vram")
        .and_then(serde_json::Value::as_u64)
        .ok_or("missing size_vram")?;
    assert!(
        size_vram <= size,
        "size_vram ({size_vram}) must be <= size ({size})"
    );
    assert!(
        model0.get("streaming_moe").is_some(),
        "streaming_moe telemetry must be present"
    );

    // 5. POST /api/embed with input: ["a", "b"] and dimensions: 64 -> embeddings.len() == 2 and embeddings[0].len() == 64
    let embed_payload = serde_json::json!({
        "model": "ollama-parity-model",
        "input": ["a", "b"],
        "dimensions": 64
    })
    .to_string();
    let embed_req = format!(
        "POST /api/embed HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{embed_payload}",
        embed_payload.len(),
    );
    let (embed_status, embed_body) = http_call(port, &embed_req)?;
    assert_eq!(embed_status, 200);
    let embed_json: serde_json::Value = serde_json::from_str(&embed_body)?;
    let embeddings = embed_json
        .get("embeddings")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing embeddings array")?;
    assert_eq!(embeddings.len(), 2);
    let first_emb = embeddings
        .first()
        .and_then(serde_json::Value::as_array)
        .ok_or("missing embeddings[0]")?;
    assert_eq!(first_emb.len(), 64);

    // 6. HEAD /api/tags, HEAD /api/version, and flat {"error": "<message>"} on /api/* error
    let head_tags_req =
        format!("HEAD /api/tags HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    let (tags_head_status, _) = http_call(port, &head_tags_req)?;
    assert_eq!(tags_head_status, 200);

    let head_ver_req = format!(
        "HEAD /api/version HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    let (version_head_status, _) = http_call(port, &head_ver_req)?;
    assert_eq!(version_head_status, 200);

    let err_payload = serde_json::json!({
        "model": "nonexistent-model-xyz",
        "messages": [{"role": "user", "content": "hi"}]
    })
    .to_string();
    let err_req = format!(
        "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err_payload}",
        err_payload.len(),
    );
    let (err_status, err_body) = http_call(port, &err_req)?;
    assert_eq!(err_status, 404);
    let err_json: serde_json::Value = serde_json::from_str(&err_body)?;
    assert!(
        err_json
            .get("error")
            .and_then(serde_json::Value::as_str)
            .is_some(),
        "Ollama /api/* error must be flat {{\"error\": \"<string>\"}}, got: {err_body}"
    );
    Ok(())
}

#[test]
fn test_ollama_native_wire_parity_all_endpoints() -> Result<(), Box<dyn std::error::Error>> {
    let server = ParityServer::start()?;

    // 1. POST /api/chat with think: true and tools: [...] -> message.thinking and message.tool_calls in NDJSON
    let chat_payload = serde_json::json!({
        "model": "ollama-parity-model",
        "stream": true,
        "think": true,
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup_city",
                "description": "Look up city details",
                "parameters": {
                    "type": "object",
                    "properties": { "name": { "type": "string" } }
                }
            }
        }],
        "messages": [
            { "role": "user", "content": "Look up Bern" }
        ]
    })
    .to_string();
    let chat_req = format!(
        "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        server.port,
        chat_payload.len(),
        chat_payload
    );
    let (status, chat_body) = http_call(server.port, &chat_req)?;
    assert_eq!(status, 200, "POST /api/chat failed: {chat_body}");

    let mut thinking_acc = String::new();
    let mut tool_calls_found = Vec::new();
    for line in chat_body.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)?;
        if let Some(msg) = val.get("message") {
            if let Some(t) = msg.get("thinking").and_then(serde_json::Value::as_str) {
                thinking_acc.push_str(t);
            }
            if let Some(arr) = msg.get("tool_calls").and_then(serde_json::Value::as_array) {
                for tc in arr {
                    tool_calls_found.push(tc.clone());
                }
            }
        }
    }
    assert_eq!(thinking_acc, "Checking tool schema.");
    assert_eq!(tool_calls_found.len(), 1);
    assert_eq!(
        tool_calls_found
            .first()
            .and_then(|tc| tc.get("function"))
            .and_then(|f| f.get("name"))
            .and_then(serde_json::Value::as_str),
        Some("lookup_city")
    );

    // 2a. POST /api/chat with messages: [] and keep_alive: 0 -> done: true, done_reason: "unload"
    let unload_payload = serde_json::json!({
        "model": "ollama-parity-model",
        "messages": [],
        "keep_alive": 0
    })
    .to_string();
    let unload_req = format!(
        "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        server.port,
        unload_payload.len(),
        unload_payload
    );
    let (unload_status, unload_body) = http_call(server.port, &unload_req)?;
    assert_eq!(unload_status, 200);
    let unload_json: serde_json::Value = serde_json::from_str(&unload_body)?;
    assert_eq!(
        unload_json.get("done").and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        unload_json
            .get("done_reason")
            .and_then(serde_json::Value::as_str),
        Some("unload")
    );

    // 2b. POST /api/chat with messages: [] and keep_alive: "5m" -> done: true, done_reason: "load"
    let load_payload = serde_json::json!({
        "model": "ollama-parity-model",
        "messages": [],
        "keep_alive": "5m"
    })
    .to_string();
    let load_req = format!(
        "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        server.port,
        load_payload.len(),
        load_payload
    );
    let (load_status, load_body) = http_call(server.port, &load_req)?;
    assert_eq!(load_status, 200);
    let load_json: serde_json::Value = serde_json::from_str(&load_body)?;
    assert_eq!(
        load_json.get("done").and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        load_json
            .get("done_reason")
            .and_then(serde_json::Value::as_str),
        Some("load")
    );

    // 3. POST /api/show -> capabilities contains "completion" and "tools"
    let show_payload = serde_json::json!({ "name": "ollama-parity-model" }).to_string();
    let show_req = format!(
        "POST /api/show HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        server.port,
        show_payload.len(),
        show_payload
    );
    let (show_status, show_body) = http_call(server.port, &show_req)?;
    assert_eq!(show_status, 200);
    let show_json: serde_json::Value = serde_json::from_str(&show_body)?;
    let caps: Vec<String> = show_json
        .get("capabilities")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing capabilities array")?
        .iter()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    assert!(caps.iter().any(|c| c == "completion"));
    assert!(caps.iter().any(|c| c == "tools"));

    verify_ps_embed_and_error_endpoints(server.port)
}
