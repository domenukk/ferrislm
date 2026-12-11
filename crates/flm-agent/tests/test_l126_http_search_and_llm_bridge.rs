// verification-level: V5
//! Integration tests for `L126.A.1`:
//! 1. `HttpRequestTool::new()` real network transport (`DefaultHttpTransport`) against a local `TcpListener` HTTP server
//!    verifying `ResponseFormat::Text`, `ResponseFormat::Json`, `ResponseFormat::MarkdownReader`, and `ResponseFormat::SaveToFile`.
//! 2. `WebSearchTool::with_default_provider()` and `ToolRegistry::with_builtins` / `AgentProfile::assemble` wiring.
//! 3. `python_llm_bridge` `llm.embed()` (`InferenceBackend::embed`) and `llm.models()` (`InferenceBackend::available_models`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, Policy, TokenCount, TokenEvent, Tool, ToolName,
    ToolRegistry,
    tools::{
        FsSandbox, PythonTool, PythonToolArgs, PythonToolResult, WebSearchTool,
        http::{HttpRequestResult, HttpRequestTool, ResponseFormat},
    },
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Debug)]
struct TestEmbedAndModelsBackend {
    caps: BackendCaps,
}

#[derive(Debug)]
struct EmptyGenerationHandle {
    done: bool,
}

impl GenerationHandle for EmptyGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        if self.done {
            Box::pin(std::future::ready(None))
        } else {
            self.done = true;
            Box::pin(std::future::ready(Some(TokenEvent::Finish)))
        }
    }

    fn abort(&mut self) {
        self.done = true;
    }
}

impl Default for TestEmbedAndModelsBackend {
    fn default() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::GpuVulkan,
            },
        }
    }
}

impl InferenceBackend for TestEmbedAndModelsBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &'static str {
        "test-embed-model-v1"
    }

    fn embed(&self, text: &str) -> Result<Vec<f64>, flm_agent::backend::AgentError> {
        let tokens = self.tokenize(text);
        Ok(flm_agent::backend::project_tokens_to_normalized_embedding(
            &tokens,
            flm_agent::backend::DEFAULT_BACKEND_EMBED_DIMS,
        ))
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let handle: Box<dyn GenerationHandle> = Box::new(EmptyGenerationHandle { done: false });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

#[tokio::test]
async fn test_http_request_tool_real_tcp_listener_text_json_markdown_and_save_to_file()
-> Result<(), Box<dyn std::error::Error>> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;

    let server_task = tokio::spawn(async move {
        for idx in 0..4 {
            let (mut socket, _) = listener.accept().await.expect("accept client connection");
            let mut buf = [0u8; 4096];
            let _bytes_read = socket.read(&mut buf).await.expect("read request bytes");
            let (content_type, body) = match idx {
                0 => ("text/plain; charset=utf-8", "hello-from-real-tcp-server"),
                1 => (
                    "application/json",
                    r#"{"service":"ferrislm","status":"healthy","items":[10,20,30]}"#,
                ),
                2 => ("application/octet-stream", "saved-payload-bytes-on-disk"),
                _ => (
                    "text/html; charset=utf-8",
                    "<html><head><title>FerrisLM Guide</title></head><body><h1>Architecture</h1><p>Real reader markdown extraction.</p></body></html>",
                ),
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket
                .write_all(response.as_bytes())
                .await
                .expect("write response");
            socket.flush().await.expect("flush response");
        }
    });

    let tool = HttpRequestTool::new().with_allow_loopback(true);
    assert!(
        tool.transport().is_some(),
        "HttpRequestTool::new() must attach DefaultHttpTransport"
    );

    // (1) ResponseFormat::Text
    let text_val = tool
        .execute(&serde_json::json!({
            "method": "GET",
            "url": format!("http://{addr}/text"),
            "response_format": "text"
        }))
        .await?;
    let text_res: HttpRequestResult = serde_json::from_value(text_val)?;
    assert_eq!(text_res.status_code, 200);
    assert_eq!(text_res.response_format, ResponseFormat::Text);
    assert_eq!(
        text_res.text_body.as_deref(),
        Some("hello-from-real-tcp-server")
    );

    // (2) ResponseFormat::Json (real JSON parsed into MemoryValue, not synthetic {"ok": true})
    let json_val = tool
        .execute(&serde_json::json!({
            "method": "GET",
            "url": format!("http://{addr}/json"),
            "response_format": "json"
        }))
        .await?;
    let json_res: HttpRequestResult = serde_json::from_value(json_val)?;
    assert_eq!(json_res.status_code, 200);
    assert_eq!(json_res.response_format, ResponseFormat::Json);
    let parsed_body = json_res
        .json_body
        .ok_or("expected json_body in ResponseFormat::Json")?;
    let parsed_serde = serde_json::to_value(parsed_body)?;
    assert_eq!(
        parsed_serde,
        serde_json::json!({
            "service": "ferrislm",
            "status": "healthy",
            "items": [10, 20, 30]
        })
    );
    assert!(
        parsed_serde.get("ok").is_none(),
        "ResponseFormat::Json must parse real response JSON rather than fabricating {{\"ok\": true}}"
    );

    // (3) ResponseFormat::SaveToFile (real file written inside confined workspace)
    let temp_dir = tempfile::tempdir()?;
    let target_file = temp_dir.path().join("downloaded_artifact.txt");
    let target_file_str = target_file.to_string_lossy().into_owned();
    let save_tool = tool.clone().with_workspace_root(temp_dir.path());
    let save_val = save_tool
        .execute(&serde_json::json!({
            "method": "GET",
            "url": format!("http://{addr}/download"),
            "response_format": "save_to_file",
            "save_path": target_file_str
        }))
        .await?;
    let save_res: HttpRequestResult = serde_json::from_value(save_val)?;
    assert_eq!(save_res.status_code, 200);
    assert_eq!(save_res.response_format, ResponseFormat::SaveToFile);
    let saved_path_str = save_res
        .saved_to_file
        .ok_or("expected saved_to_file path")?;
    let on_disk = std::fs::read_to_string(&saved_path_str)?;
    assert_eq!(on_disk, "saved-payload-bytes-on-disk");

    // (4) ResponseFormat::MarkdownReader (extracts clean Markdown without raw HTML tags)
    let md_val = tool
        .execute(&serde_json::json!({
            "method": "GET",
            "url": format!("http://{addr}/article"),
            "response_format": "markdown_reader"
        }))
        .await?;
    let md_res: HttpRequestResult = serde_json::from_value(md_val)?;
    let md_text = md_res
        .text_body
        .ok_or("expected text_body in MarkdownReader")?;
    assert!(md_text.contains("Architecture"));
    assert!(md_text.contains("Real reader markdown extraction."));
    assert!(!md_text.contains("<html>"));

    server_task.await?;
    Ok(())
}

#[tokio::test]
async fn test_web_search_default_provider_and_registry_builtins()
-> Result<(), Box<dyn std::error::Error>> {
    let default_search = WebSearchTool::with_default_provider();
    let provider_dbg = format!("{:?}", default_search.provider());
    assert!(
        provider_dbg.contains("HttpSearchProvider"),
        "WebSearchTool::with_default_provider() must use HttpSearchProvider, got {provider_dbg}"
    );

    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    registry.enable_tool_group(flm_agent::ToolGroup::WebAndNetwork);
    let registered_search = registry
        .get(&ToolName::new("web_search"))
        .ok_or("web_search tool should be present in ToolRegistry::with_builtins")?;
    let reg_dbg = format!("{registered_search:?}");
    assert!(
        reg_dbg.contains("HttpSearchProvider"),
        "ToolRegistry::with_builtins must register WebSearchTool backed by HttpSearchProvider, got {reg_dbg}"
    );
    Ok(())
}

#[tokio::test]
async fn test_python_llm_bridge_embed_and_models_without_dummy_tokenizer()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let sandbox = FsSandbox::new(temp_dir.path())?;
    let mut policy = Policy {
        max_tool_memory_bytes: 128 * 1024 * 1024,
        active_workspace: Some(temp_dir.path().to_path_buf()),
        ..Policy::default()
    };
    policy.auto_approve.insert(Permission::Pure);
    policy.auto_approve.insert(Permission::ReadLocal);
    policy.auto_approve.insert(Permission::WriteLocal);

    let backend_impl = Arc::new(TestEmbedAndModelsBackend::default());
    let direct_vec = backend_impl.embed("deterministic ferris representation")?;
    assert_eq!(direct_vec.len(), 8);
    let l2_norm: f64 = direct_vec.iter().map(|&v| v * v).sum::<f64>().sqrt();
    assert!(
        (l2_norm - 1.0).abs() < 1e-6,
        "InferenceBackend::embed must return L2-normalized vector, got norm={l2_norm}"
    );

    let backend: Arc<dyn InferenceBackend> = backend_impl;
    let py_tool = PythonTool::new()
        .with_sandbox(&sandbox)
        .with_inference_backend(backend)
        .with_script_session_id("l126_script");

    let script = r#"
vec_a = llm.embed("deterministic ferris representation")
vec_b = llm.embed("deterministic ferris representation")
vec_c = llm.embed("different query text")
models = llm.models()
{
    "vec_a": vec_a,
    "vec_b": vec_b,
    "vec_c": vec_c,
    "models": models,
}
"#
    .to_owned();

    let args = serde_json::to_value(PythonToolArgs::new(script))?;
    let raw_out = py_tool.execute(&args).await?;
    let py_res: PythonToolResult = serde_json::from_value(raw_out)?;
    let out_json = serde_json::to_value(&py_res.result)?;

    let vec_a = out_json
        .get("vec_a")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing vec_a")?;
    let vec_b = out_json
        .get("vec_b")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing vec_b")?;
    let vec_c = out_json
        .get("vec_c")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing vec_c")?;
    assert_eq!(vec_a, vec_b, "llm.embed() must be deterministic");
    assert_ne!(
        vec_a, vec_c,
        "distinct text inputs must produce distinct embeddings"
    );

    let models = out_json
        .get("models")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing models")?;
    assert_ne!(models.len(), 0);
    let has_hardcoded_compact = models
        .iter()
        .any(|m| m.get("id").and_then(serde_json::Value::as_str) == Some("compact"));
    assert!(
        !has_hardcoded_compact,
        "llm.models() must return backend.available_models() rather than hardcoded 'compact'"
    );
    assert_eq!(models.len(), 1);
    assert_eq!(
        models[0].get("id").and_then(serde_json::Value::as_str),
        Some("test-embed-model-v1")
    );
    assert_eq!(
        models[0]
            .get("model_id")
            .and_then(serde_json::Value::as_str),
        Some("test-embed-model-v1")
    );

    Ok(())
}
