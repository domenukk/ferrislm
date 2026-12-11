//! Shared strict provider wire types, probe tool, and mobile transport chaos servers
//! for `test_remote_protocols_and_mobile_resilience_gate_r`.
#![forbid(unsafe_code)]

use std::{
    io::Write as _,
    net::SocketAddr,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Router,
    body::Body,
    http::{HeaderMap, HeaderValue, StatusCode},
    response::Response,
    routing::post,
};
use flate2::{Compression, write::GzEncoder};
use flm_agent::{InferenceBackend, Permission, Tool, sdk::llm_tool, tool::RustToolAdapter};
use flm_chat::{
    ChatApp, ChatConfig,
    catalogue::{DEFAULT_MODEL_NAME, ModelStatus},
    remote_transport::{HEADER_FLM_COMPLETION_ID, HEADER_LAST_EVENT_ID},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    task::JoinHandle,
};

pub(crate) fn mpsc_to_sse_body(rx: tokio::sync::mpsc::Receiver<axum::body::Bytes>) -> Body {
    let stream = futures::stream::unfold(rx, |mut rx| async move {
        let chunk = rx.recv().await?;
        Some((Ok::<axum::body::Bytes, std::io::Error>(chunk), rx))
    });
    Body::from_stream(stream)
}

pub(crate) async fn spawn_axum_router(router: Router) -> (SocketAddr, JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test listener");
    let addr = listener.local_addr().expect("local addr");
    let handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::trace!(error = %err, "test axum server exited");
        }
    });
    (addr, handle)
}

pub(crate) async fn open_chat_app_with_backend(
    dir: &Path,
    backend: Arc<dyn InferenceBackend>,
    model_name: &str,
) -> ChatApp {
    let mut cfg = ChatConfig::new(dir);
    cfg.workdir = dir.to_path_buf();
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend).await.expect("open ChatApp");
    app.catalogue()
        .write()
        .await
        .set_status(model_name, ModelStatus::Ready, None);
    app.catalogue()
        .write()
        .await
        .set_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None);
    app
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ProbeNodeResult {
    pub(crate) node: String,
    pub(crate) healthy: bool,
}

/// Read-only node probe tool for multi-step protocol tests.
#[llm_tool(effect = "read_only", sanitize)]
async fn probe_node(
    /// Target node identifier.
    node: String,
) -> Result<ProbeNodeResult, String> {
    Ok(ProbeNodeResult {
        node,
        healthy: true,
    })
}

pub(crate) fn make_probe_tool() -> Arc<dyn Tool> {
    Arc::new(RustToolAdapter::new(ProbeNode, Permission::Pure))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StrictOpenAiFunctionSpec {
    #[serde(rename = "name")]
    pub(crate) _name: String,
    #[serde(rename = "description")]
    pub(crate) _description: String,
    #[serde(rename = "parameters")]
    pub(crate) _parameters: Value,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StrictOpenAiToolSpec {
    #[serde(rename = "type")]
    pub(crate) _kind: String,
    #[serde(rename = "function")]
    pub(crate) _function: StrictOpenAiFunctionSpec,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StrictOpenAiToolCallFn {
    #[serde(rename = "name")]
    pub(crate) _name: String,
    #[serde(rename = "arguments")]
    pub(crate) _arguments: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StrictOpenAiToolCall {
    pub(crate) id: String,
    #[serde(rename = "type")]
    pub(crate) _kind: String,
    #[serde(rename = "function")]
    pub(crate) _function: StrictOpenAiToolCallFn,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StrictOpenAiMessage {
    pub(crate) role: String,
    #[serde(default)]
    pub(crate) content: Option<Value>,
    #[serde(default)]
    pub(crate) tool_calls: Vec<StrictOpenAiToolCall>,
    #[serde(default)]
    pub(crate) tool_call_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StrictOpenAiStandardRequest {
    #[serde(rename = "model")]
    pub(crate) _model: String,
    #[serde(rename = "stream")]
    pub(crate) _stream: bool,
    #[serde(default, rename = "temperature")]
    pub(crate) _temperature: Option<f32>,
    #[serde(default, rename = "top_p")]
    pub(crate) _top_p: Option<f32>,
    #[serde(default, rename = "max_tokens")]
    pub(crate) _max_tokens: Option<u32>,
    #[serde(default, rename = "tools")]
    pub(crate) _tools: Vec<StrictOpenAiToolSpec>,
    pub(crate) messages: Vec<StrictOpenAiMessage>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StrictOpenAiReasoningRequest {
    pub(crate) model: String,
    #[serde(rename = "stream")]
    pub(crate) _stream: bool,
    #[serde(default)]
    pub(crate) max_completion_tokens: Option<u32>,
    #[serde(default, rename = "tools")]
    pub(crate) _tools: Vec<StrictOpenAiToolSpec>,
    #[serde(rename = "messages")]
    pub(crate) _messages: Vec<StrictOpenAiMessage>,
}

pub(crate) async fn spawn_cross_completion_mismatch_server()
-> (SocketAddr, Arc<AtomicUsize>, JoinHandle<()>) {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_c = Arc::clone(&attempts);
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move |headers: HeaderMap| {
            let counter = Arc::clone(&attempts_c);
            async move {
                let idx = counter.fetch_add(1, Ordering::SeqCst);
                if idx == 0 {
                    let (tx, rx) = tokio::sync::mpsc::channel(4);
                    tokio::spawn(async move {
                        if let Err(err) = tx
                            .send(axum::body::Bytes::from(concat!(
                                "id: cmpl_A:1\r\n",
                                "data: {\"id\":\"cmpl_A\",\"choices\":[{\"delta\":{\"content\":\"Alpha \"}}]}\r\n\r\n",
                                "id: cmpl_A:2\r\n",
                                "data: {\"id\":\"cmpl_A\",\"choices\":[{\"delta\":{\"content\":\"Beta \"}}]}\r\n\r\n",
                            )))
                            .await
                        {
                            tracing::trace!(error = %err, "cmpl_A send closed");
                        }
                    });
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .header(HEADER_FLM_COMPLETION_ID, "cmpl_A")
                        .body(mpsc_to_sse_body(rx))
                        .expect("sse")
                } else {
                    assert!(headers.get(HEADER_LAST_EVENT_ID).is_some());
                    let body = concat!(
                        "id: cmpl_B:1\r\n",
                        "data: {\"id\":\"cmpl_B\",\"choices\":[{\"delta\":{\"content\":\"WRONG_1 \"}}]}\r\n\r\n",
                        "id: cmpl_B:2\r\n",
                        "data: {\"id\":\"cmpl_B\",\"choices\":[{\"delta\":{\"content\":\"WRONG_2 \"}}]}\r\n\r\n",
                        "id: cmpl_B:3\r\n",
                        "data: {\"id\":\"cmpl_B\",\"choices\":[{\"delta\":{\"content\":\"SPLICE_POISON\"}}]}\r\n\r\n",
                        "data: [DONE]\r\n\r\n"
                    );
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .header(HEADER_FLM_COMPLETION_ID, "cmpl_B")
                        .body(Body::from(body))
                        .expect("sse")
                }
            }
        }),
    );
    let (addr, handle) = spawn_axum_router(router).await;
    (addr, attempts, handle)
}

pub(crate) async fn spawn_http_410_gone_resume_server()
-> (SocketAddr, Arc<AtomicUsize>, JoinHandle<()>) {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_c = Arc::clone(&attempts);
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move |headers: HeaderMap| {
            let counter = Arc::clone(&attempts_c);
            async move {
                let idx = counter.fetch_add(1, Ordering::SeqCst);
                if idx == 0 {
                    let (tx, rx) = tokio::sync::mpsc::channel(4);
                    tokio::spawn(async move {
                        if let Err(err) = tx
                            .send(axum::body::Bytes::from(
                                "id: cmpl_410:1\r\ndata: {\"id\":\"cmpl_410\",\"choices\":[{\"delta\":{\"content\":\"Start \"}}]}\r\n\r\n",
                            ))
                            .await
                        {
                            tracing::trace!(error = %err, "cmpl_410 send closed");
                        }
                    });
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .header(HEADER_FLM_COMPLETION_ID, "cmpl_410")
                        .body(mpsc_to_sse_body(rx))
                        .expect("sse")
                } else {
                    assert!(headers.get(HEADER_LAST_EVENT_ID).is_some());
                    Response::builder()
                        .status(StatusCode::GONE)
                        .body(Body::from(r#"{"error":{"message":"stream slot evicted"}}"#))
                        .expect("410 response")
                }
            }
        }),
    );
    let (addr, handle) = spawn_axum_router(router).await;
    (addr, attempts, handle)
}

pub(crate) async fn spawn_mid_line_fin_server() -> (SocketAddr, JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind fin");
    let addr = listener.local_addr().expect("addr");
    let handle = tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 2048];
            if let Err(err) = sock.read(&mut buf).await {
                tracing::trace!(error = %err, "fin server read failed");
            }
            let raw_resp = concat!(
                "HTTP/1.1 200 OK\r\n",
                "Content-Type: text/event-stream\r\n",
                "Connection: close\r\n\r\n",
                "data: {\"id\":\"cmpl_fin\",\"choices\":[{\"delta\":{\"content\":\"CleanPrefix\"}}]}\r\n\r\n",
                "data: {\"id\":\"cmpl_fin\",\"choices\":[{\"delta\":{\"content\":\"TRUNCATED_JSON"
            );
            if let Err(err) = sock.write_all(raw_resp.as_bytes()).await {
                tracing::trace!(error = %err, "fin server write failed");
            }
            if let Err(err) = sock.shutdown().await {
                tracing::trace!(error = %err, "fin server shutdown failed");
            }
        }
    });
    (addr, handle)
}

pub(crate) async fn spawn_gzip_sse_server() -> (SocketAddr, JoinHandle<()>) {
    let router = Router::new().route(
        "/v1/chat/completions",
        post(|headers: HeaderMap| async move {
            let accept_enc = match headers.get("accept-encoding") {
                Some(val) => val.to_str().expect("ascii accept-encoding"),
                None => "",
            };
            assert!(
                accept_enc.contains("gzip"),
                "Remote transport must advertise Accept-Encoding: gzip, got: {accept_enc:?}"
            );
            let sse_plain = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"Gzipped \"}}]}\r\n\r\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"mobile SSE works!\"}}]}\r\n\r\n",
                "data: [DONE]\r\n\r\n"
            );
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(sse_plain.as_bytes()).expect("gzip write");
            let compressed = enc.finish().expect("gzip finish");
            let mid = compressed.len() >> 1;
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                if let Err(err) = tx
                    .send(axum::body::Bytes::copy_from_slice(&compressed[..mid]))
                    .await
                {
                    tracing::trace!(error = %err, "gzip chunk 1 closed");
                    return;
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
                if let Err(err) = tx
                    .send(axum::body::Bytes::copy_from_slice(&compressed[mid..]))
                    .await
                {
                    tracing::trace!(error = %err, "gzip chunk 2 closed");
                }
            });
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .header("content-encoding", "gzip")
                .body(mpsc_to_sse_body(rx))
                .expect("gzip sse")
        }),
    );
    spawn_axum_router(router).await
}

pub(crate) async fn spawn_slow_uplink_server() -> (SocketAddr, Arc<AtomicUsize>, JoinHandle<()>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_c = Arc::clone(&calls);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind slow uplink");
    let addr = listener.local_addr().expect("addr");
    let handle = tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let counter = Arc::clone(&calls_c);
            tokio::spawn(async move {
                counter.fetch_add(1, Ordering::SeqCst);
                let mut hdr_buf = Vec::new();
                let mut byte = [0u8; 1];
                while !hdr_buf.ends_with(b"\r\n\r\n") {
                    match sock.read(&mut byte).await {
                        Ok(0) => return,
                        Ok(_) => hdr_buf.push(byte[0]),
                        Err(err) => {
                            tracing::trace!(error = %err, "slow uplink header read closed");
                            return;
                        }
                    }
                }
                let hdr_str = String::from_utf8_lossy(&hdr_buf);
                let content_len: usize = hdr_str
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        if !k.trim().eq_ignore_ascii_case("content-length") {
                            return None;
                        }
                        match v.trim().parse::<usize>() {
                            Ok(n) => Some(n),
                            Err(err) => {
                                tracing::trace!(error = %err, "bad content-length");
                                None
                            }
                        }
                    })
                    .expect("content-length header present");
                let mut remaining = content_len;
                let mut chunk = vec![0u8; (content_len >> 2).max(1024)];
                for _ in 0..4 {
                    if remaining == 0 {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(80)).await;
                    let to_read = remaining.min(chunk.len());
                    if let Err(err) = sock.read_exact(&mut chunk[..to_read]).await {
                        tracing::trace!(error = %err, "slow uplink read_exact aborted");
                        return;
                    }
                    remaining -= to_read;
                }
                while remaining > 0 {
                    let to_read = remaining.min(chunk.len());
                    if let Err(err) = sock.read_exact(&mut chunk[..to_read]).await {
                        tracing::trace!(error = %err, "slow uplink tail aborted");
                        return;
                    }
                    remaining -= to_read;
                }
                let resp = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Connection: close\r\n\r\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Slow uplink succeeded!\"},\"finish_reason\":\"stop\"}]}\r\n\r\n",
                    "data: [DONE]\r\n\r\n"
                );
                if let Err(err) = sock.write_all(resp.as_bytes()).await {
                    tracing::trace!(error = %err, "slow uplink write failed");
                }
            });
        }
    });
    (addr, calls, handle)
}

pub(crate) async fn spawn_retry_after_120_server() -> (SocketAddr, Arc<AtomicUsize>, JoinHandle<()>)
{
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_c = Arc::clone(&calls);
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let c = Arc::clone(&calls_c);
            async move {
                c.fetch_add(1, Ordering::SeqCst);
                let mut resp = Response::new(Body::from(
                    r#"{"error":{"code":"rate_limit_exceeded","message":"Rate limit; retry in 120s"}}"#,
                ));
                *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
                resp.headers_mut()
                    .insert("Retry-After", HeaderValue::from_static("120"));
                resp
            }
        }),
    );
    let (addr, handle) = spawn_axum_router(router).await;
    (addr, calls, handle)
}
