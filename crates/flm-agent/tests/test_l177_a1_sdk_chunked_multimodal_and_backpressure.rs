// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! Integration tests for `L177.A.1`:
//! 1. Single-mutex `ToolExecutionTraceLog` consolidation and `clear()`.
//! 2. RFC 9112 stateful `Transfer-Encoding: chunked` HTTP/SSE decoding (mid-JSON splits,
//!    `;chunk-ext` parameters, trailer headers, `MAX_HTTP_CHUNK_BYTES`, and inner `io::Error` propagation)
//!    + Anthropic `{"type": "message_stop"}` immediate completion (`< 200ms`) on keep-alive sockets.
//! 3. Multimodal `Image` / `Audio` / `Video` / PDF `Document` byte fidelity over loopback
//!    `OpenAI`, Gemini, and Anthropic endpoints.
//! 4. Lossless streaming backpressure (`64+` rapid chunks over `streaming_channel_buffer(4)`),
//!    serialized concurrent `send()`, and `ToolCallingStyle::Native` tool-schema deduplication
//!    matching `agent.inspect_context()`.

#![cfg(not(target_arch = "wasm32"))]

use std::{
    collections::VecDeque,
    error::Error as StdError,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, Message, NextEventFuture, Role, TokenCount, TokenEvent,
    prelude::*,
    sdk::{remote_backend::MAX_HTTP_CHUNK_BYTES, tools::ToolExecutionTraceLog},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::oneshot,
};

const BURST_TOKEN_COUNT: usize = 72;
const KEEP_ALIVE_HOLD_DURATION: Duration = Duration::from_secs(10);
const ANTHROPIC_STOP_MAX_ELAPSED: Duration = Duration::from_millis(200);
const LOOPBACK_HOST: &str = "127.0.0.1:0";
const HEADER_END_SEQ: &[u8; 4] = b"\r\n\r\n";

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
struct ProbeLookupArgs {
    key: String,
}

async fn read_http_request_body(stream: &mut TcpStream) -> Result<(String, Vec<u8>), String> {
    let mut buf = Vec::with_capacity(4096);
    let mut temp = [0u8; 2048];
    let header_end = loop {
        let n = stream
            .read(&mut temp)
            .await
            .map_err(|e| format!("read request headers failed: {e}"))?;
        if n == 0 {
            return Err("EOF before end of HTTP request headers".to_owned());
        }
        if let Some(chunk) = temp.get(..n) {
            buf.extend_from_slice(chunk);
        }
        if let Some(pos) = buf
            .windows(HEADER_END_SEQ.len())
            .position(|w| w == HEADER_END_SEQ)
        {
            break pos + HEADER_END_SEQ.len();
        }
    };
    let header_slice = buf.get(..header_end).ok_or("header slice out of bounds")?;
    let headers_str = String::from_utf8_lossy(header_slice).into_owned();
    let content_len_opt = headers_str
        .lines()
        .find_map(|line| {
            let (name, val) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| val.trim().parse::<usize>())
        })
        .transpose()
        .map_err(|e| format!("invalid request Content-Length: {e}"))?;
    let content_len = match content_len_opt.as_ref() {
        Some(&val) => val,
        None => 0usize,
    };
    while buf.len() < header_end.saturating_add(content_len) {
        let n = stream
            .read(&mut temp)
            .await
            .map_err(|e| format!("read request body failed: {e}"))?;
        if n == 0 {
            break;
        }
        if let Some(chunk) = temp.get(..n) {
            buf.extend_from_slice(chunk);
        }
    }
    let body_end = header_end.saturating_add(content_len).min(buf.len());
    let body = buf
        .get(header_end..body_end)
        .map_or_else(Vec::new, <[u8]>::to_vec);
    Ok((headers_str, body))
}

fn encode_http_chunk(payload: &[u8], ext: Option<&str>) -> Vec<u8> {
    let header = match ext {
        Some(e) => format!("{:x};{e}\r\n", payload.len()),
        None => format!("{:x}\r\n", payload.len()),
    };
    let mut frame = Vec::with_capacity(header.len() + payload.len() + 2);
    frame.extend_from_slice(header.as_bytes());
    frame.extend_from_slice(payload);
    frame.extend_from_slice(b"\r\n");
    frame
}

fn json_str<'a>(val: &'a Value, pointer: &str) -> Result<&'a str, String> {
    val.pointer(pointer)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string at JSON pointer '{pointer}' in {val}"))
}

#[test]
fn test_single_mutex_tool_execution_trace_log_and_clear() {
    assert_eq!(
        size_of::<ToolExecutionTraceLog>(),
        size_of::<usize>(),
        "ToolExecutionTraceLog must consolidate all maps behind a single Arc<Mutex<ToolExecutionTraceState>>"
    );

    let trace = ToolExecutionTraceLog::new();
    trace.record_start_for_call(None, "probe", r#"{"seq":1}"#.to_owned());
    trace.record_start_for_call(Some("call_42"), "probe", r#"{"seq":42}"#.to_owned());
    trace.record_finish_for_call(Some("call_42"), "probe", "out_42".to_owned());
    trace.record_finish_for_call(None, "probe", "out_1".to_owned());

    assert_eq!(trace.latest_args("probe"), r#"{"seq":42}"#);
    assert_eq!(trace.latest_output("probe"), "out_1");
    assert_eq!(
        trace.take_args_for_call("call_42", "probe"),
        r#"{"seq":42}"#
    );
    assert_eq!(trace.take_output_for_call("call_42", "probe"), "out_42");
    assert_eq!(trace.take_args_for_call("missing", "probe"), r#"{"seq":1}"#);
    assert_eq!(trace.take_output_for_call("missing", "probe"), "out_1");

    trace.clear();
    assert_eq!(trace.latest_args("probe"), "");
    assert_eq!(trace.latest_output("probe"), "");
    assert_eq!(trace.take_args("probe"), "");
    assert_eq!(trace.take_output("probe"), "");
}

fn spawn_rfc9112_chunked_and_oversized_server(
    listener: TcpListener,
) -> tokio::task::JoinHandle<Result<(), String>> {
    tokio::spawn(async move {
        // Request 1: SSE chunked stream split mid-JSON with chunk extensions + trailers on keep-alive socket
        let (mut s1, _) = listener
            .accept()
            .await
            .map_err(|e| format!("accept 1: {e}"))?;
        let (req1_hdrs, _) = read_http_request_body(&mut s1).await?;
        assert_ne!(req1_hdrs, "");
        let resp_hdr = concat!(
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/event-stream\r\n",
            "Transfer-Encoding: chunked\r\n",
            "Connection: keep-alive\r\n\r\n"
        );
        s1.write_all(resp_hdr.as_bytes())
            .await
            .map_err(|e| format!("write hdr 1: {e}"))?;
        let raw_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Chunked-\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"MidJson-OK\"}}]}\n\n"
        );
        let splits = [11usize, 13, 7, 19, 9, 17];
        let mut cursor = 0usize;
        let bytes = raw_sse.as_bytes();
        for (i, &step) in splits.iter().enumerate() {
            if cursor >= bytes.len() {
                break;
            }
            let end = (cursor + step).min(bytes.len());
            let ext = (i % 2 == 0).then_some("part=mid;lang=en");
            if let Some(piece) = bytes.get(cursor..end) {
                let frame = encode_http_chunk(piece, ext);
                s1.write_all(&frame)
                    .await
                    .map_err(|e| format!("write chunk: {e}"))?;
                s1.flush().await.map_err(|e| format!("flush chunk: {e}"))?;
            }
            cursor = end;
        }
        if let Some(rem) = bytes.get(cursor..).filter(|s| !s.is_empty()) {
            s1.write_all(&encode_http_chunk(rem, Some("tail=1")))
                .await
                .map_err(|e| format!("write remainder: {e}"))?;
        }
        s1.write_all(b"0;ext=ok\r\nX-Stream-Trailer: verified\r\n\r\n")
            .await
            .map_err(|e| format!("write terminal chunk: {e}"))?;
        s1.flush()
            .await
            .map_err(|e| format!("flush terminal: {e}"))?;
        tokio::spawn(async move {
            tokio::time::sleep(KEEP_ALIVE_HOLD_DURATION).await;
            drop(s1);
        });

        // Request 2: Oversized HTTP chunk (> MAX_HTTP_CHUNK_BYTES) rejected immediately
        let (mut s2, _) = listener
            .accept()
            .await
            .map_err(|e| format!("accept 2: {e}"))?;
        let (req2_hdrs, _) = read_http_request_body(&mut s2).await?;
        assert_ne!(req2_hdrs, "");
        let bad_size = MAX_HTTP_CHUNK_BYTES + 1;
        let bad_resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{bad_size:x};bomb=1\r\n{{\"x\":1}}\r\n0\r\n\r\n"
        );
        s2.write_all(bad_resp.as_bytes())
            .await
            .map_err(|e| format!("write bad chunk: {e}"))?;
        if let Err(err) = s2.shutdown().await {
            assert!(
                err.kind() == std::io::ErrorKind::BrokenPipe
                    || err.kind() == std::io::ErrorKind::ConnectionReset,
                "unexpected loopback s2 shutdown error after oversized chunk: {err}"
            );
        }
        Ok::<(), String>(())
    })
}

#[tokio::test]
async fn test_rfc9112_chunked_mid_json_split_and_error_guards() -> Result<(), Box<dyn StdError>> {
    let listener = TcpListener::bind(LOOPBACK_HOST).await?;
    let addr = listener.local_addr()?;
    let server_task = spawn_rfc9112_chunked_and_oversized_server(listener);

    let spec = RemoteModelSpec::openai_compatible(format!("http://{addr}/v1"), "chunk-model")
        .with_protocol(RemoteProtocol::OpenAiCompatible)
        .with_idle_timeout(Duration::from_secs(3));
    let agent = Agent::builder()
        .remote_model_spec(spec)
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .await?;

    let started = Instant::now();
    let reply = agent.chat_text("Test mid-JSON chunked SSE").await?;
    assert_eq!(reply, "Chunked-MidJson-OK");
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "0;ext=ok terminal chunk with trailer must finish without waiting for keep-alive close"
    );

    let err_res = agent.chat_text("Trigger oversized chunk").await;
    let err_msg = match err_res {
        Ok(unexpected) => {
            return Err(format!("expected oversized chunk error, got '{unexpected}'").into());
        }
        Err(err) => err.to_string(),
    };
    assert!(
        err_msg.contains("MAX_HTTP_CHUNK_BYTES"),
        "expected MAX_HTTP_CHUNK_BYTES error diagnostic, got: {err_msg}"
    );

    server_task.await??;
    Ok(())
}

#[tokio::test]
async fn test_anthropic_message_stop_finishes_under_200ms_on_keep_alive_socket()
-> Result<(), Box<dyn StdError>> {
    let listener = TcpListener::bind(LOOPBACK_HOST).await?;
    let addr = listener.local_addr()?;

    let server_task = tokio::spawn(async move {
        let (mut stream, _) = listener
            .accept()
            .await
            .map_err(|e| format!("accept anthropic: {e}"))?;
        let (req_hdrs, _) = read_http_request_body(&mut stream).await?;
        assert_ne!(req_hdrs, "");
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
            )
            .await
            .map_err(|e| format!("write headers: {e}"))?;

        let sse_payload = concat!(
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"AnthropicKeepAliveOk\"}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        let mid = 53usize;
        if let Some(first_half) = sse_payload.as_bytes().get(..mid) {
            stream
                .write_all(&encode_http_chunk(first_half, Some("seg=a")))
                .await
                .map_err(|e| format!("write chunk a: {e}"))?;
        }
        if let Some(second_half) = sse_payload.as_bytes().get(mid..) {
            stream
                .write_all(&encode_http_chunk(second_half, Some("seg=b")))
                .await
                .map_err(|e| format!("write chunk b: {e}"))?;
        }
        stream
            .flush()
            .await
            .map_err(|e| format!("flush anthropic sse: {e}"))?;

        tokio::time::sleep(KEEP_ALIVE_HOLD_DURATION).await;
        drop(stream);
        Ok::<(), String>(())
    });

    let spec = RemoteModelSpec::new(format!("http://{addr}/v1/messages"), "claude-sonnet-4-6")
        .with_protocol(RemoteProtocol::AnthropicMessages)
        .with_api_key("sk-ant-test")
        .with_idle_timeout(Duration::from_secs(5));
    let agent = Agent::builder()
        .remote_model_spec(spec)
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .await?;

    let t0 = Instant::now();
    let reply = agent.chat_text("Ping keep-alive Anthropic").await?;
    let elapsed = t0.elapsed();
    assert_eq!(reply, "AnthropicKeepAliveOk");
    assert!(
        elapsed < ANTHROPIC_STOP_MAX_ELAPSED,
        "Anthropic message_stop must finish in < 200ms on keep-alive socket, took {elapsed:?}"
    );

    server_task.abort();
    Ok(())
}

async fn spawn_single_shot_sse_capture_server(
    sse_response_body: &'static str,
) -> Result<(std::net::SocketAddr, oneshot::Receiver<Value>), Box<dyn StdError>> {
    let listener = TcpListener::bind(LOOPBACK_HOST).await?;
    let addr = listener.local_addr()?;
    let (body_tx, body_rx) = oneshot::channel::<Value>();
    tokio::spawn(async move {
        let Ok((mut stream, _)) = listener.accept().await else {
            return;
        };
        let Ok((hdrs, raw_body)) = read_http_request_body(&mut stream).await else {
            return;
        };
        if hdrs.is_empty() {
            return;
        }
        let Ok(parsed_json) = serde_json::from_slice::<Value>(&raw_body) else {
            return;
        };
        if body_tx.send(parsed_json).is_err() {
            return;
        }
        let mut wire = Vec::new();
        wire.extend_from_slice(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
        );
        wire.extend_from_slice(&encode_http_chunk(sse_response_body.as_bytes(), None));
        wire.extend_from_slice(b"0\r\n\r\n");
        stream
            .write_all(&wire)
            .await
            .expect("loopback sse capture response write must succeed");
    });
    Ok((addr, body_rx))
}

fn sample_binary_payload(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let offset = match u8::try_from((i * 37) % 251).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            seed.wrapping_add(offset)
        })
        .collect()
}

async fn verify_openai_multimodal_wire(
    png_bytes: &[u8],
    unpadded_jpeg_bytes: &[u8],
    wav_bytes: &[u8],
) -> Result<(), Box<dyn StdError>> {
    let (addr, rx) = spawn_single_shot_sse_capture_server(
        "data: {\"choices\":[{\"delta\":{\"content\":\"openai-mm-ok\"}}]}\n\ndata: [DONE]\n\n",
    )
    .await?;
    let img_bytes = Image::from_bytes(png_bytes, "image/png");
    let unpadded_b64 = Image::from_bytes(unpadded_jpeg_bytes, "image/jpeg")
        .to_base64()
        .trim_end_matches('=')
        .to_owned();
    let img_b64 = Image::from_base64(unpadded_b64, "image/jpeg");
    assert_eq!(img_b64.bytes(), unpadded_jpeg_bytes);

    let malformed = Image::from_base64("%%%not-valid-base64%%%", "image/png");
    assert_eq!(malformed.bytes().len(), 0);

    let audio = Audio::from_bytes(wav_bytes, "audio/wav");
    assert_eq!(audio.bytes(), wav_bytes);

    let agent = Agent::builder()
        .remote_model_spec(
            RemoteModelSpec::openai_compatible(format!("http://{addr}/v1"), "gpt-4o")
                .with_protocol(RemoteProtocol::OpenAiCompatible),
        )
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .await?;

    let reply = agent
        .chat_text(Content::from(vec![
            ContentPrimitive::from("Lead prompt"),
            ContentPrimitive::Image(img_bytes.clone()),
            ContentPrimitive::from("Middle separator"),
            ContentPrimitive::Image(img_b64.clone()),
            ContentPrimitive::Audio(audio.clone()),
            ContentPrimitive::from("Tail question"),
        ]))
        .await?;
    assert_eq!(reply, "openai-mm-ok");

    let body = rx.await?;
    let user_msg = body
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|msgs| {
            msgs.iter()
                .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        })
        .ok_or("missing OpenAI user message")?;
    let parts = user_msg
        .get("content")
        .and_then(Value::as_array)
        .ok_or("OpenAI multimodal content must be an array")?;
    assert_eq!(parts.len(), 6);
    assert_eq!(json_str(user_msg, "/content/0/type")?, "text");
    assert_eq!(json_str(user_msg, "/content/0/text")?, "Lead prompt");
    assert_eq!(json_str(user_msg, "/content/1/type")?, "image_url");
    assert_eq!(
        json_str(user_msg, "/content/1/image_url/url")?,
        format!("data:image/png;base64,{}", img_bytes.to_base64())
    );
    assert_eq!(json_str(user_msg, "/content/2/text")?, "Middle separator");
    assert_eq!(
        json_str(user_msg, "/content/3/image_url/url")?,
        format!("data:image/jpeg;base64,{}", img_b64.to_base64())
    );
    assert_eq!(json_str(user_msg, "/content/4/type")?, "input_audio");
    assert_eq!(json_str(user_msg, "/content/4/input_audio/format")?, "wav");
    assert_eq!(
        json_str(user_msg, "/content/4/input_audio/data")?,
        audio.to_base64()
    );
    assert_eq!(json_str(user_msg, "/content/5/text")?, "Tail question");
    Ok(())
}

async fn verify_gemini_and_anthropic_multimodal_wire(
    png_bytes: &[u8],
    wav_bytes: &[u8],
    mp4_bytes: &[u8],
    pdf_bytes: &[u8],
) -> Result<(), Box<dyn StdError>> {
    let img = Image::from_bytes(png_bytes, "image/png");
    let aud = Audio::from_bytes(wav_bytes, "audio/mpeg");
    let vid = Video::from_bytes(mp4_bytes, "video/mp4");
    let pdf = Document::from_bytes("report.pdf", "application/pdf", pdf_bytes);
    assert_eq!(vid.bytes(), mp4_bytes);
    assert_eq!(pdf.bytes(), pdf_bytes);

    let (gem_addr, gem_rx) = spawn_single_shot_sse_capture_server(
        "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"gemini-mm-ok\"}]},\"finishReason\":\"STOP\"}]}\n\n",
    )
    .await?;
    let gem_agent = Agent::builder()
        .remote_model_spec(
            RemoteModelSpec::new(format!("http://{gem_addr}/v1beta"), "gemini-2.5-pro")
                .with_protocol(RemoteProtocol::GeminiNative)
                .with_api_key("gem-key"),
        )
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .await?;
    let gem_reply = gem_agent
        .chat_text(Content::from(vec![
            ContentPrimitive::from("Gemini intro"),
            ContentPrimitive::Image(img.clone()),
            ContentPrimitive::Audio(aud.clone()),
            ContentPrimitive::Video(vid.clone()),
            ContentPrimitive::from("Gemini outro"),
        ]))
        .await?;
    assert_eq!(gem_reply, "gemini-mm-ok");
    let gem_body = gem_rx.await?;
    let gem_parts = gem_body
        .pointer("/contents/0/parts")
        .and_then(Value::as_array)
        .ok_or("missing Gemini parts")?;
    assert_eq!(gem_parts.len(), 5);
    assert_eq!(
        json_str(&gem_body, "/contents/0/parts/0/text")?,
        "Gemini intro"
    );
    assert_eq!(
        json_str(&gem_body, "/contents/0/parts/1/inlineData/mimeType")?,
        "image/png"
    );
    assert_eq!(
        json_str(&gem_body, "/contents/0/parts/1/inlineData/data")?,
        img.to_base64()
    );
    assert_eq!(
        json_str(&gem_body, "/contents/0/parts/2/inlineData/mimeType")?,
        "audio/mpeg"
    );
    assert_eq!(
        json_str(&gem_body, "/contents/0/parts/2/inlineData/data")?,
        aud.to_base64()
    );
    assert_eq!(
        json_str(&gem_body, "/contents/0/parts/3/inlineData/mimeType")?,
        "video/mp4"
    );
    assert_eq!(
        json_str(&gem_body, "/contents/0/parts/3/inlineData/data")?,
        vid.to_base64()
    );
    assert_eq!(
        json_str(&gem_body, "/contents/0/parts/4/text")?,
        "Gemini outro"
    );

    let (ant_addr, ant_rx) = spawn_single_shot_sse_capture_server(
        concat!(
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"anthropic-mm-ok\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        ),
    )
    .await?;
    let ant_agent = Agent::builder()
        .remote_model_spec(
            RemoteModelSpec::new(
                format!("http://{ant_addr}/v1/messages"),
                "claude-sonnet-4-6",
            )
            .with_protocol(RemoteProtocol::AnthropicMessages)
            .with_api_key("ant-key"),
        )
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .await?;
    let ant_reply = ant_agent
        .chat_text(Content::from(vec![
            ContentPrimitive::from("Anthropic intro"),
            ContentPrimitive::Image(img.clone()),
            ContentPrimitive::Document(pdf.clone()),
            ContentPrimitive::Audio(aud.clone()),
            ContentPrimitive::from("Anthropic outro"),
        ]))
        .await?;
    assert_eq!(ant_reply, "anthropic-mm-ok");
    let ant_body = ant_rx.await?;
    let ant_blocks = ant_body
        .pointer("/messages/0/content")
        .and_then(Value::as_array)
        .ok_or("missing Anthropic blocks")?;
    assert_eq!(ant_blocks.len(), 5);
    assert_eq!(json_str(&ant_body, "/messages/0/content/0/type")?, "text");
    assert_eq!(
        json_str(&ant_body, "/messages/0/content/0/text")?,
        "Anthropic intro"
    );
    assert_eq!(json_str(&ant_body, "/messages/0/content/1/type")?, "image");
    assert_eq!(
        json_str(&ant_body, "/messages/0/content/1/source/type")?,
        "base64"
    );
    assert_eq!(
        json_str(&ant_body, "/messages/0/content/1/source/media_type")?,
        "image/png"
    );
    assert_eq!(
        json_str(&ant_body, "/messages/0/content/1/source/data")?,
        img.to_base64()
    );
    assert_eq!(
        json_str(&ant_body, "/messages/0/content/2/type")?,
        "document"
    );
    assert_eq!(
        json_str(&ant_body, "/messages/0/content/2/source/media_type")?,
        "application/pdf"
    );
    assert_eq!(
        json_str(&ant_body, "/messages/0/content/2/source/data")?,
        pdf.to_base64()
    );
    assert_eq!(json_str(&ant_body, "/messages/0/content/3/type")?, "text");
    let ant_audio_text = json_str(&ant_body, "/messages/0/content/3/text")?;
    assert!(
        !ant_audio_text.contains(&aud.to_base64()),
        "Anthropic unsupported audio fallback must NEVER dump raw base64 into Text block: {ant_audio_text}"
    );
    assert!(ant_audio_text.contains("audio/mpeg") && ant_audio_text.contains("omitted"));
    assert_eq!(
        json_str(&ant_body, "/messages/0/content/4/text")?,
        "Anthropic outro"
    );
    Ok(())
}

#[tokio::test]
async fn test_multimodal_roundtrip_across_openai_gemini_and_anthropic()
-> Result<(), Box<dyn StdError>> {
    let png_bytes = sample_binary_payload(0x89, 513);
    let jpeg_bytes = sample_binary_payload(0xFF, 257);
    let wav_bytes = sample_binary_payload(0x52, 389);
    let mp4_bytes = sample_binary_payload(0x1C, 301);
    let pdf_bytes = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF".to_vec();

    verify_openai_multimodal_wire(&png_bytes, &jpeg_bytes, &wav_bytes).await?;
    verify_gemini_and_anthropic_multimodal_wire(&png_bytes, &wav_bytes, &mp4_bytes, &pdf_bytes)
        .await?;
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MockToolSupport {
    Enabled,
    Disabled,
}

#[derive(Debug)]
struct BurstAndSlowMockBackend {
    caps: BackendCaps,
    steps: Mutex<VecDeque<(Vec<TokenEvent>, Duration)>>,
    captured_requests: Mutex<Vec<GenerateRequest>>,
    in_flight: AtomicUsize,
    max_concurrent: AtomicUsize,
}

impl BurstAndSlowMockBackend {
    fn new(tool_support: MockToolSupport, steps: Vec<(Vec<TokenEvent>, Duration)>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: tool_support == MockToolSupport::Enabled,
                max_context_length: TokenCount::new(65_536),
                execution_path: ExecutionPath::Remote,
            },
            steps: Mutex::new(steps.into()),
            captured_requests: Mutex::new(Vec::new()),
            in_flight: AtomicUsize::new(0),
            max_concurrent: AtomicUsize::new(0),
        }
    }

    fn captured_requests(&self) -> Vec<GenerateRequest> {
        self.captured_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

struct VecEventHandle {
    events: VecDeque<TokenEvent>,
}

impl std::fmt::Debug for VecEventHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VecEventHandle")
            .field("remaining", &self.events.len())
            .finish()
    }
}

impl GenerationHandle for VecEventHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.pop_front() })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

impl InferenceBackend for BurstAndSlowMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &'static str {
        "burst-mock-v1"
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.captured_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(req);
        let (events, delay) = self
            .steps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| {
                (
                    vec![TokenEvent::Content("done".into()), TokenEvent::Finish],
                    Duration::ZERO,
                )
            });
        Box::pin(async move {
            let active = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_concurrent.fetch_max(active, Ordering::SeqCst);
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            let handle: Box<dyn GenerationHandle> = Box::new(VecEventHandle {
                events: events.into(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_lossless_backpressure_over_small_buffer_before_polling()
-> Result<(), Box<dyn StdError>> {
    let mut step0 = Vec::with_capacity(4);
    step0.push(TokenEvent::Reasoning("plan-step-0".to_owned()));
    step0.push(TokenEvent::Content(
        r#"<tool_call>{"name":"probe_lookup","arguments":{"key":"alpha"}}</tool_call>"#.to_owned(),
    ));
    step0.push(TokenEvent::Finish);

    let mut step1 = Vec::with_capacity(BURST_TOKEN_COUNT + 4);
    step1.push(TokenEvent::Reasoning("plan-step-1".to_owned()));
    let mut expected_text = String::new();
    for idx in 0..BURST_TOKEN_COUNT {
        let piece = format!("token{idx:03} ");
        expected_text.push_str(&piece);
        step1.push(TokenEvent::Content(piece));
    }
    step1.push(TokenEvent::Finish);

    let backend = Arc::new(BurstAndSlowMockBackend::new(
        MockToolSupport::Enabled,
        vec![(step0, Duration::ZERO), (step1, Duration::ZERO)],
    ));
    let bridge = AgyBridge::builder()
        .streaming_channel_buffer(4)
        .with_backend(backend.clone())
        .build()?;

    let agent = bridge
        .agent(
            AgentConfig::builder()
                .system_instructions("Custom SDK system header.")
                .capabilities(CapabilitiesConfig::custom_tools_only())
                .policies([PolicyRule::AllowAll])
                .build(),
        )
        .tool_fn(
            "probe_lookup",
            "Looks up a configuration value by key.",
            |args: ProbeLookupArgs| async move { Ok(format!("val={}", args.key)) },
        )
        .await?;

    assert_eq!(agent.stream_channel_buffer_size(), 4);
    let pre_inspect = agent.inspect_context();

    let mut handle = agent.chat("Run burst turn").await?;
    // Deliberately sleep BEFORE polling `ChatResponseHandle` so all 72+ chunks queue up!
    tokio::time::sleep(Duration::from_millis(80)).await;

    let mut got_text = String::new();
    let mut got_thoughts = Vec::new();
    let mut got_tool_calls = Vec::new();
    let mut got_tool_results = Vec::new();
    let mut got_steps = Vec::new();
    while let Some(chunk_res) = handle.next_chunk().await {
        match chunk_res? {
            StreamChunk::Text(t) => got_text.push_str(&t),
            StreamChunk::Thought(th) => got_thoughts.push(th),
            StreamChunk::ToolCall {
                name, arguments, ..
            } => got_tool_calls.push((name, arguments)),
            StreamChunk::ToolResult {
                name,
                output,
                is_error,
                ..
            } => {
                got_tool_results.push((name, output, is_error));
            }
            StreamChunk::Step(s) => got_steps.push(s),
        }
    }

    assert!(
        got_text.ends_with(&expected_text),
        "all {BURST_TOKEN_COUNT} rapid text tokens must survive buffer=4 without drops"
    );
    assert_eq!(got_thoughts, vec!["plan-step-0", "plan-step-1"]);
    let first_call = got_tool_calls.first().ok_or("missing ToolCall chunk")?;
    assert_eq!(first_call.0, "probe_lookup");
    assert!(first_call.1.contains("alpha"));
    let tool_result_entry = got_tool_results.first().ok_or("missing ToolResult chunk")?;
    assert_eq!(tool_result_entry.0, "probe_lookup");
    assert_eq!(tool_result_entry.1, "val=alpha");
    assert!(!tool_result_entry.2);
    assert_eq!(got_steps.len(), 2);

    // Verify Native tool-schema deduplication & inspect_context() match!
    let reqs = backend.captured_requests();
    let captured_req = reqs.first().ok_or("missing captured GenerateRequest")?;
    assert!(
        captured_req
            .tools
            .iter()
            .any(|t| t.name.as_str() == "probe_lookup"),
        "native backend must receive probe_lookup in GenerateRequest.tools"
    );
    let first_msg = captured_req
        .messages
        .first()
        .ok_or("missing system message")?;
    let first_part = first_msg.content.first().ok_or("missing system part")?;
    let wire_sys_text = match first_part {
        flm_agent::ContentPart::Text(t) => t.as_str(),
        other => return Err(format!("expected system text part, got {other:?}").into()),
    };
    assert!(
        !wire_sys_text.contains("Available tools:") && !wire_sys_text.contains("| schema:"),
        "native tool backend Role::System must NOT duplicate tool schemas: {wire_sys_text}"
    );
    assert_eq!(
        pre_inspect.system_instructions_bytes,
        wire_sys_text.len(),
        "agent.inspect_context() system_instructions_bytes must match exact Role::System sent on wire"
    );
    Ok(())
}

#[tokio::test]
async fn test_concurrent_send_serialization_and_non_native_prompted_tools()
-> Result<(), Box<dyn StdError>> {
    let slow_backend = Arc::new(BurstAndSlowMockBackend::new(
        MockToolSupport::Disabled,
        vec![
            (
                vec![TokenEvent::Content("reply-one".into()), TokenEvent::Finish],
                Duration::from_millis(50),
            ),
            (
                vec![TokenEvent::Content("reply-two".into()), TokenEvent::Finish],
                Duration::from_millis(50),
            ),
        ],
    ));

    let agent = Agent::builder()
        .backend(slow_backend.clone())
        .system_instructions("Non-native backend prompt.")
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .tool_fn(
            "probe_lookup",
            "Looks up a configuration value by key.",
            |args: ProbeLookupArgs| async move { Ok(args.key) },
        )
        .await?;

    let pre_inspect = agent.inspect_context();

    agent.send("first concurrent message").await?;
    agent.send("second concurrent message").await?;
    assert!(
        !agent.is_idle().await?,
        "agent must remain non-idle while serialized turns are active"
    );

    agent.wait_for_idle().await?;
    assert!(agent.is_idle().await?);
    assert_eq!(
        slow_backend.max_concurrent.load(Ordering::SeqCst),
        1,
        "concurrent send() calls on the same AgentHandle must serialize via turn_mutex"
    );
    assert_eq!(agent.turn_count().await?, 2);

    let all_msgs: Vec<Message> = agent.messages();
    let roles: Vec<Role> = all_msgs.iter().map(|m| m.role).collect();
    assert_eq!(
        roles,
        vec![
            Role::System,
            Role::User,
            Role::Assistant,
            Role::User,
            Role::Assistant,
        ],
        "messages() must retain System + 2*(User + Assistant) without clobbering: {all_msgs:?}"
    );

    let hist = agent.history().await?;
    let hist_contents: Vec<&str> = hist.iter().map(|m| m.content.as_str()).collect();
    assert_eq!(
        hist_contents,
        vec![
            "first concurrent message",
            "reply-one",
            "second concurrent message",
            "reply-two",
        ]
    );

    // Non-native backend (`supports_tools: false`) MUST use PromptedParser in Role::System and match inspect_context!
    let sys_part = all_msgs
        .first()
        .and_then(|m| m.content.first())
        .ok_or("missing system part")?;
    let sys_text = match sys_part {
        flm_agent::ContentPart::Text(t) => t.as_str(),
        other => return Err(format!("expected system text, got {other:?}").into()),
    };
    assert!(
        sys_text.contains("Available tools:") && sys_text.contains("probe_lookup"),
        "non-native backend must include PromptedParser tool schema in Role::System"
    );
    assert_eq!(pre_inspect.system_instructions_bytes, sys_text.len());
    Ok(())
}
