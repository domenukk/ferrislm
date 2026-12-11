// verification-level: V5
//! Remote Models Serve + Client Round-Trip Acceptance Suite (L40.8 & L38.A2).
//!
//! Enforces `docs/design/serve.md` §16.6, §16.7 and TODO L40.8:
//! - Boots a real local `flm-serve` HTTP server serving a `RemoteBackend` model connected
//!   to an upstream model server on ephemeral ports.
//! - Exercises round-trip requests through `RemoteBackend` and HTTP/SSE/NDJSON clients
//!   across all three wire surfaces:
//!   1. `OpenAI` surface (`/v1/chat/completions` and `/v1/completions`)
//!   2. Ollama surface (`/api/chat` and `/api/generate`)
//!   3. llama.cpp surface (`/completion`)
//! - Verifies non-streaming and streaming (SSE / NDJSON) round trips, token usage telemetry,
//!   and strict `<think>...</think>` reasoning block stripping across all surfaces.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{sync::Arc, time::Duration};

use flm_common::GenerationConfig;
use flm_serve::{
    CompletionChunk, CompletionRequest, IncomingChatMessage, InferenceBackend,
    LlamaCppCompletionChunk, LlamaCppCompletionResponse, OllamaChatResponse,
    OllamaGenerateResponse, PromptInput, RemoteBackend, RemoteConfig, ServeConfig, Server,
    api::{dto::ChatCompletionRequest, tool_dto::CapabilitiesResponse},
    client::RemoteTokenEvent,
    names::{
        EXECUTION_PATH_REMOTE_HTTP, HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON, PATH_API_CHAT,
        PATH_API_GENERATE, PATH_COMPLETION, PATH_V1_COMPLETIONS, PATH_V1_FLM_CAPABILITIES,
        REMOTE_ADAPTER_PREFIX, SSE_DATA_PREFIX, SSE_DONE_PAYLOAD, TAG_THINK_END, TAG_THINK_START,
    },
};
use futures::StreamExt;

static ACCEPTANCE_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const TEST_MODEL_NAME: &str = "flm-remote-acceptance-model";
const TEST_UPSTREAM_ADAPTER: &str = "Scripted Upstream Reasoning Adapter";
const TEST_PROMPT: &str = "What is 6 * 7?";
const EXPECTED_REASONING: &str = "Step 1: analyze query. Step 2: compute 6 * 7 = 42.";
const EXPECTED_VISIBLE_CONTENT: &str = "The answer to your question is 42.";
const TEST_HOST: &str = "127.0.0.1";

#[derive(Debug)]
struct ScriptedReasoningBackend {
    model: String,
    adapter: String,
}

impl ScriptedReasoningBackend {
    fn new(model: &str, adapter: &str) -> Self {
        Self {
            model: model.to_owned(),
            adapter: adapter.to_owned(),
        }
    }
}

impl InferenceBackend for ScriptedReasoningBackend {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn chat_template_style(
        &self,
    ) -> Result<flm_serve::backend::ChatTemplateStyle, flm_serve::backend::ChatTemplateStyleError>
    {
        Ok(flm_serve::backend::ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> flm_serve::backend::ModelDescriptor {
        flm_serve::backend::ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        None
    }

    fn adapter_name(&self) -> String {
        self.adapter.clone()
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let count = prompt.split_whitespace().count().max(1);
        let tokens: Vec<u32> = (0..count)
            .map(|i| u32::try_from(i + 1).unwrap_or(1))
            .collect();
        Ok(tokens)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(format!("decoded_{}_tokens", tokens.len()))
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        // Deliberately split <think> tags and content across discrete streaming tokens
        let chunks = [
            "<th",
            "ink>",
            "Step 1: analyze query. ",
            "Step 2: compute 6 * 7 = 42.",
            "</th",
            "ink>",
            "The answer",
            " to your question",
            " is 42.",
        ];

        let mut full = String::new();
        for (idx, piece) in chunks.iter().enumerate() {
            full.push_str(piece);
            let tid = u32::try_from(idx + 1).unwrap_or(1);
            let keep_going = callback(piece, tid)?;
            if !keep_going {
                break;
            }
        }
        Ok(full)
    }
}

struct ServerNode {
    server: Arc<Server>,
    port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl ServerNode {
    fn start(backend: Arc<dyn InferenceBackend>) -> Result<Self, Box<dyn std::error::Error>> {
        let config = ServeConfig {
            host: TEST_HOST.to_owned(),
            port: 0,
            ..ServeConfig::default()
        };
        let server = Server::bind("127.0.0.1:0", backend, config)?;
        let port = server.local_addr()?.port();
        let server_arc = Arc::new(server);
        let s_clone = Arc::clone(&server_arc);

        let handle = std::thread::spawn(move || {
            if let Err(e) = s_clone.run_sync() {
                tracing::debug!("Server thread exited: {e}");
            }
        });

        let mut connected = false;
        for _ in 0..50 {
            if std::net::TcpStream::connect((TEST_HOST, port)).is_ok() {
                connected = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if !connected {
            return Err("Timed out waiting for server to accept connections".into());
        }

        Ok(Self {
            server: server_arc,
            port,
            handle: Some(handle),
        })
    }

    fn base_url(&self) -> String {
        format!("http://{TEST_HOST}:{}", self.port)
    }
}

impl Drop for ServerNode {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take()
            && let Err(e) = h.join()
        {
            tracing::warn!("Server thread join error: {e:?}");
        }
    }
}

struct TwoTierRemoteHarness {
    _upstream_node: ServerNode,
    serve_node: ServerNode,
    client: RemoteBackend,
    http_client: reqwest::Client,
}

impl TwoTierRemoteHarness {
    fn boot() -> Result<Self, Box<dyn std::error::Error>> {
        let upstream_backend = Arc::new(ScriptedReasoningBackend::new(
            TEST_MODEL_NAME,
            TEST_UPSTREAM_ADAPTER,
        ));
        let upstream_node = ServerNode::start(upstream_backend)?;

        let remote_cfg = RemoteConfig::builder(upstream_node.base_url())
            .model_name(TEST_MODEL_NAME)
            .chat_template_style(flm_serve::backend::ChatTemplateStyle::Bailing)
            .timeout(Duration::from_secs(15))
            .build()?;
        let remote_backend = Arc::new(RemoteBackend::new(remote_cfg)?);

        // Serve server serving the RemoteBackend model
        let serve_node = ServerNode::start(remote_backend)?;

        let client_cfg = RemoteConfig::builder(serve_node.base_url())
            .model_name(TEST_MODEL_NAME)
            .timeout(Duration::from_secs(15))
            .build()?;
        let client = RemoteBackend::new(client_cfg)?;
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()?;

        Ok(Self {
            _upstream_node: upstream_node,
            serve_node,
            client,
            http_client,
        })
    }

    async fn http_get(&self, path: &str) -> Result<(u16, String), Box<dyn std::error::Error>> {
        let url = format!("{}{path}", self.serve_node.base_url());
        let resp = self.http_client.get(&url).send().await?;
        let status = resp.status().as_u16();
        let text = resp.text().await?;
        Ok((status, text))
    }

    async fn http_post(
        &self,
        path: &str,
        body: &str,
    ) -> Result<(u16, String), Box<dyn std::error::Error>> {
        let url = format!("{}{path}", self.serve_node.base_url());
        let resp = self
            .http_client
            .post(&url)
            .header(HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON)
            .body(body.to_owned())
            .send()
            .await?;
        let status = resp.status().as_u16();
        let text = resp.text().await?;
        Ok((status, text))
    }
}

fn assert_no_thinking_leak(surface_label: &str, text: &str) {
    assert!(
        !text.contains(TAG_THINK_START),
        "{surface_label} leaked opening {TAG_THINK_START} tag in content: {text:?}"
    );
    assert!(
        !text.contains(TAG_THINK_END),
        "{surface_label} leaked closing {TAG_THINK_END} tag in content: {text:?}"
    );
    assert!(
        !text.contains("Step 1: analyze query"),
        "{surface_label} leaked internal reasoning text into visible content: {text:?}"
    );
}

#[tokio::test]
async fn test_remote_adapter_name_and_capabilities() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = ACCEPTANCE_MUTEX.lock().await;
    let harness = TwoTierRemoteHarness::boot()?;

    let adapter = harness.client.adapter_name();
    assert!(
        adapter.starts_with(REMOTE_ADAPTER_PREFIX),
        "RemoteBackend::adapter_name must start with {REMOTE_ADAPTER_PREFIX}, got: {adapter}"
    );

    let (status, body) = harness.http_get(PATH_V1_FLM_CAPABILITIES).await?;
    assert_eq!(status, 200, "GET {PATH_V1_FLM_CAPABILITIES} failed: {body}");
    let caps: CapabilitiesResponse = serde_json::from_str(&body)?;
    assert_eq!(caps.model, TEST_MODEL_NAME);
    assert!(
        caps.device.device_name.starts_with(REMOTE_ADAPTER_PREFIX),
        "Capabilities device_name must reflect RemoteBackend adapter_name, got: {}",
        caps.device.device_name
    );
    assert_eq!(caps.device.execution_path, EXECUTION_PATH_REMOTE_HTTP);
    Ok(())
}

#[tokio::test]
async fn test_openai_chat_completions_non_streaming_and_streaming()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = ACCEPTANCE_MUTEX.lock().await;
    let harness = TwoTierRemoteHarness::boot()?;

    // 1. Non-streaming round trip via RemoteBackend client
    let non_stream_req = ChatCompletionRequest {
        model: Some(TEST_MODEL_NAME.to_owned()),
        messages: vec![IncomingChatMessage::user(TEST_PROMPT)],
        temperature: Some(0.0),
        max_tokens: Some(64),
        stream: Some(false),
        seed: Some(42),
        greedy: Some(true),
        enable_thinking: Some(true),
        ..Default::default()
    };

    let resp = harness.client.chat_completions(&non_stream_req).await?;
    assert_eq!(resp.choices.len(), 1);
    let msg = &resp.choices[0].message;
    let visible = msg.content.as_deref().unwrap_or("");
    assert_no_thinking_leak("OpenAI /v1/chat/completions non-streaming", visible);
    assert_eq!(visible, EXPECTED_VISIBLE_CONTENT);
    assert_eq!(
        msg.reasoning_content.as_deref(),
        Some(EXPECTED_REASONING),
        "OpenAI non-streaming chat completion must extract reasoning_content"
    );
    assert!(resp.usage.prompt_tokens > 0, "prompt_tokens must be > 0");
    assert!(
        resp.usage.completion_tokens > 0,
        "completion_tokens must be > 0"
    );
    assert_eq!(
        resp.usage.total_tokens,
        resp.usage.prompt_tokens + resp.usage.completion_tokens
    );

    // 2. Streaming SSE round trip via RemoteBackend client
    let mut stream = harness.client.stream_chat_events(&non_stream_req).await?;
    let mut accumulated_content = String::new();
    let mut accumulated_reasoning = String::new();
    let mut content_chunk_count = 0usize;
    let mut got_done = false;

    while let Some(item) = stream.next().await {
        match item? {
            RemoteTokenEvent::Content(delta) => {
                assert_no_thinking_leak("OpenAI /v1/chat/completions streaming delta", &delta);
                accumulated_content.push_str(&delta);
                content_chunk_count += 1;
            }
            RemoteTokenEvent::Reasoning(r_delta) => {
                accumulated_reasoning.push_str(&r_delta);
            }
            RemoteTokenEvent::Done { .. } => {
                got_done = true;
            }
            RemoteTokenEvent::ToolCall(_) | RemoteTokenEvent::Error(_) => {}
        }
    }

    assert!(got_done, "Expected Done event on OpenAI streaming SSE");
    assert!(
        content_chunk_count >= 2,
        "Expected multiple incremental content chunks on OpenAI SSE stream, got {content_chunk_count}"
    );
    assert_no_thinking_leak(
        "OpenAI /v1/chat/completions streaming accumulated",
        &accumulated_content,
    );
    assert_eq!(accumulated_content, EXPECTED_VISIBLE_CONTENT);
    assert_eq!(accumulated_reasoning.trim(), EXPECTED_REASONING);
    Ok(())
}

#[tokio::test]
async fn test_openai_completions_non_streaming_and_streaming()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = ACCEPTANCE_MUTEX.lock().await;
    let harness = TwoTierRemoteHarness::boot()?;

    // 1. Non-streaming /v1/completions round trip via RemoteBackend client
    let req = CompletionRequest {
        model: Some(TEST_MODEL_NAME.to_owned()),
        prompt: PromptInput::Single(TEST_PROMPT.to_owned()),
        max_tokens: Some(64),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        n: None,
        stream: Some(false),
        logprobs: None,
        echo: None,
        stop: None,
        presence_penalty: None,
        frequency_penalty: None,
        best_of: None,
        logit_bias: None,
        user: None,
        seed: Some(42),
        greedy: Some(true),
        ..Default::default()
    };

    let resp = harness.client.completions(&req).await?;
    assert_eq!(resp.choices.len(), 1);
    let text = &resp.choices[0].text;
    assert_no_thinking_leak("OpenAI /v1/completions non-streaming", text);
    assert_eq!(text, EXPECTED_VISIBLE_CONTENT);
    assert!(resp.usage.prompt_tokens > 0);
    assert!(resp.usage.completion_tokens > 0);
    assert_eq!(
        resp.usage.total_tokens,
        resp.usage.prompt_tokens + resp.usage.completion_tokens
    );

    // 2. Streaming SSE /v1/completions round trip
    let stream_body = serde_json::json!({
        "model": TEST_MODEL_NAME,
        "prompt": TEST_PROMPT,
        "max_tokens": 64,
        "stream": true
    })
    .to_string();

    let (status, raw_sse) = harness.http_post(PATH_V1_COMPLETIONS, &stream_body).await?;
    assert_eq!(
        status, 200,
        "POST {PATH_V1_COMPLETIONS} stream failed: {raw_sse}"
    );

    let mut accumulated_text = String::new();
    let mut text_chunks = 0usize;
    let mut saw_done = false;

    for line in raw_sse.lines() {
        let trimmed = line.trim();
        if let Some(payload) = trimmed.strip_prefix(SSE_DATA_PREFIX) {
            let data = payload.trim();
            if data == SSE_DONE_PAYLOAD {
                saw_done = true;
                break;
            }
            let chunk: CompletionChunk = serde_json::from_str(data)?;
            if let Some(choice) = chunk.choices.first()
                && !choice.text.is_empty()
            {
                assert_no_thinking_leak("OpenAI /v1/completions streaming chunk", &choice.text);
                accumulated_text.push_str(&choice.text);
                text_chunks += 1;
            }
        }
    }

    assert!(saw_done, "Expected [DONE] marker on /v1/completions stream");
    assert!(
        text_chunks >= 2,
        "Expected incremental chunks on /v1/completions stream, got {text_chunks}"
    );
    assert_no_thinking_leak(
        "OpenAI /v1/completions streaming accumulated",
        &accumulated_text,
    );
    assert_eq!(accumulated_text, EXPECTED_VISIBLE_CONTENT);
    Ok(())
}

#[tokio::test]
async fn test_ollama_chat_and_generate_non_streaming_and_streaming()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = ACCEPTANCE_MUTEX.lock().await;
    let harness = TwoTierRemoteHarness::boot()?;

    // 1. Ollama /api/chat non-streaming (stream: false)
    let chat_non_stream = serde_json::json!({
        "model": TEST_MODEL_NAME,
        "messages": [{"role": "user", "content": TEST_PROMPT}],
        "stream": false
    })
    .to_string();
    let (status, body) = harness.http_post(PATH_API_CHAT, &chat_non_stream).await?;
    assert_eq!(status, 200, "Ollama /api/chat non-stream failed: {body}");
    let chat_resp: OllamaChatResponse = serde_json::from_str(body.trim())?;
    assert!(chat_resp.done);
    assert_no_thinking_leak("Ollama /api/chat non-streaming", &chat_resp.message.content);
    assert_eq!(chat_resp.message.content, EXPECTED_VISIBLE_CONTENT);

    // 2. Ollama /api/chat streaming NDJSON (stream: true)
    let chat_stream = serde_json::json!({
        "model": TEST_MODEL_NAME,
        "messages": [{"role": "user", "content": TEST_PROMPT}],
        "stream": true
    })
    .to_string();
    let (status, ndjson) = harness.http_post(PATH_API_CHAT, &chat_stream).await?;
    assert_eq!(status, 200, "Ollama /api/chat stream failed: {ndjson}");

    let mut acc_chat = String::new();
    let mut chat_chunks = 0usize;
    let mut saw_chat_done = false;
    for line in ndjson.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let chunk: OllamaChatResponse = serde_json::from_str(trimmed)?;
        if chunk.done {
            saw_chat_done = true;
        }
        if !chunk.message.content.is_empty() {
            assert_no_thinking_leak("Ollama /api/chat streaming chunk", &chunk.message.content);
            acc_chat.push_str(&chunk.message.content);
            chat_chunks += 1;
        }
    }
    assert!(
        saw_chat_done,
        "Expected done: true on Ollama /api/chat NDJSON stream"
    );
    assert!(
        chat_chunks >= 2,
        "Expected incremental NDJSON chunks on Ollama /api/chat stream, got {chat_chunks}"
    );
    assert_no_thinking_leak("Ollama /api/chat streaming accumulated", &acc_chat);
    assert_eq!(acc_chat, EXPECTED_VISIBLE_CONTENT);

    // 3. Ollama /api/generate non-streaming (stream: false)
    let gen_non_stream = serde_json::json!({
        "model": TEST_MODEL_NAME,
        "prompt": TEST_PROMPT,
        "stream": false
    })
    .to_string();
    let (status, body) = harness
        .http_post(PATH_API_GENERATE, &gen_non_stream)
        .await?;
    assert_eq!(
        status, 200,
        "Ollama /api/generate non-stream failed: {body}"
    );
    let gen_resp: OllamaGenerateResponse = serde_json::from_str(body.trim())?;
    assert!(gen_resp.done);
    assert_no_thinking_leak("Ollama /api/generate non-streaming", &gen_resp.response);
    assert_eq!(gen_resp.response, EXPECTED_VISIBLE_CONTENT);

    // 4. Ollama /api/generate streaming NDJSON (stream: true)
    let gen_stream = serde_json::json!({
        "model": TEST_MODEL_NAME,
        "prompt": TEST_PROMPT,
        "stream": true
    })
    .to_string();
    let (status, ndjson) = harness.http_post(PATH_API_GENERATE, &gen_stream).await?;
    assert_eq!(status, 200, "Ollama /api/generate stream failed: {ndjson}");

    let mut acc_gen = String::new();
    let mut gen_chunks = 0usize;
    let mut saw_gen_done = false;
    for line in ndjson.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let chunk: OllamaGenerateResponse = serde_json::from_str(trimmed)?;
        if chunk.done {
            saw_gen_done = true;
        }
        if !chunk.response.is_empty() {
            assert_no_thinking_leak("Ollama /api/generate streaming chunk", &chunk.response);
            acc_gen.push_str(&chunk.response);
            gen_chunks += 1;
        }
    }
    assert!(
        saw_gen_done,
        "Expected done: true on Ollama /api/generate NDJSON stream"
    );
    assert!(
        gen_chunks >= 2,
        "Expected incremental NDJSON chunks on Ollama /api/generate stream, got {gen_chunks}"
    );
    assert_no_thinking_leak("Ollama /api/generate streaming accumulated", &acc_gen);
    assert_eq!(acc_gen, EXPECTED_VISIBLE_CONTENT);
    Ok(())
}

#[tokio::test]
async fn test_llamacpp_completion_non_streaming_and_streaming()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = ACCEPTANCE_MUTEX.lock().await;
    let harness = TwoTierRemoteHarness::boot()?;

    // 1. llama.cpp /completion non-streaming (stream: false)
    let non_stream_body = serde_json::json!({
        "prompt": TEST_PROMPT,
        "n_predict": 64,
        "stream": false
    })
    .to_string();
    let (status, body) = harness.http_post(PATH_COMPLETION, &non_stream_body).await?;
    assert_eq!(
        status, 200,
        "llama.cpp /completion non-streaming failed: {body}"
    );
    let resp: LlamaCppCompletionResponse = serde_json::from_str(body.trim())?;
    assert!(resp.stop);
    assert_no_thinking_leak("llama.cpp /completion non-streaming", &resp.content);
    assert_eq!(resp.content, EXPECTED_VISIBLE_CONTENT);

    // 2. llama.cpp /completion streaming SSE (stream: true)
    let stream_body = serde_json::json!({
        "prompt": TEST_PROMPT,
        "n_predict": 64,
        "stream": true
    })
    .to_string();
    let (status, raw_sse) = harness.http_post(PATH_COMPLETION, &stream_body).await?;
    assert_eq!(
        status, 200,
        "llama.cpp /completion streaming failed: {raw_sse}"
    );

    let mut acc_content = String::new();
    let mut chunk_count = 0usize;
    let mut saw_stop = false;
    for line in raw_sse.lines() {
        let trimmed = line.trim();
        if let Some(payload) = trimmed.strip_prefix(SSE_DATA_PREFIX) {
            let data = payload.trim();
            if data.is_empty() {
                continue;
            }
            let chunk: LlamaCppCompletionChunk = serde_json::from_str(data)?;
            if chunk.stop {
                saw_stop = true;
            }
            if !chunk.content.is_empty() {
                assert_no_thinking_leak("llama.cpp /completion streaming chunk", &chunk.content);
                acc_content.push_str(&chunk.content);
                chunk_count += 1;
            }
        }
    }

    assert!(
        saw_stop,
        "Expected stop: true on final llama.cpp streaming chunk"
    );
    assert!(
        chunk_count >= 2,
        "Expected incremental chunks on llama.cpp SSE stream, got {chunk_count}"
    );
    assert_no_thinking_leak("llama.cpp /completion streaming accumulated", &acc_content);
    assert_eq!(acc_content, EXPECTED_VISIBLE_CONTENT);
    Ok(())
}
